from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import stat
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .accuracy import _baseline_accuracies, accuracy_report, compact_report

MAX_DATASET_BYTES = 5 * 1024 * 1024
MAX_DATASET_LINE_BYTES = 1024 * 1024
MAX_DATASET_CASES = 10_000
MAX_RESPONSE_BYTES = 10 * 1024 * 1024

# Cyrillic letters that read as the Latin
# letter or digit they resemble in listings
# yet compare as a different identity, so a
# case id or intent carrying one impersonates
# the clean spelling instead of naming one
# case or intent. Only the letters that look
# like Latin letters or digits are listed;
# other Cyrillic letters stay valid.
_CYRILLIC_LOOKALIKE_LETTERS = (
    "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
    "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
    "\u0455\u0456\u0458\u04bb\u0501"
)

# Greek letters that read as the Latin
# letter they resemble in listings yet
# compare as a different identity, so a
# case id or intent carrying one impersonates
# the clean spelling the same way. Only the
# letters that look like Latin letters are
# listed; other Greek letters stay valid.
_GREEK_LOOKALIKE_LETTERS = (
    "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"
    "\u03b1\u03b3\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c0\u03c1\u03c4\u03c5\u03c7\u03c9"
)


def _is_blank_rendering(char: str) -> bool:
    # Variation selectors, the combining grapheme
    # joiner and filler letters render as nothing
    # (or only restyle a neighbour) yet carry mark
    # or letter categories, so the invisible
    # category checks below never see them: an
    # identity carrying one shows as the clean
    # spelling in listings while comparing as a
    # different case or intent, as project
    # identities already reject them.
    code = ord(char)
    return (
        char in "\u034f\u115f\u1160\u2800\u3164\uffa0"
        or 0x180B <= code <= 0x180D
        or code == 0x180F
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
    )


def _contains_unassigned_or_private_use(value: str) -> bool:
    # An unassigned or private-use character has
    # no agreed rendering, so it shows as a box
    # or blank in listings while comparing as a
    # different identity, impersonating the clean
    # spelling the same way a blank-rendering
    # character does, as project identities
    # already reject them.
    return any(
        unicodedata.category(char) in ("Cn", "Co") for char in value
    )


def _contains_orphan_mark(value: str) -> bool:
    # A combining mark with no letter or digit
    # before it has nothing to combine with, so
    # it renders on a dotted placeholder or
    # vanishes in listings while comparing as a
    # different identity. A mark riding on a
    # letter stays valid, as project identities
    # already judge it.
    return any(
        unicodedata.category(char).startswith("M")
        and (index == 0 or value[index - 1] in "-_ .")
        for index, char in enumerate(value)
    )


def _contains_fullwidth(value: str) -> bool:
    # A fullwidth letter or digit reads as the ASCII
    # letter or digit in listings yet compares as a
    # different identity, so it impersonates the
    # ASCII spelling the same way a lookalike letter
    # does. Only the fullwidth Latin letters and
    # digits are listed; other fullwidth forms stay
    # valid.
    return any(
        "\uff10" <= char <= "\uff19"
        or "\uff21" <= char <= "\uff3a"
        or "\uff41" <= char <= "\uff5a"
        for char in value
    )


def _contains_dot_impostor(value: str) -> bool:
    # An ideographic, fullwidth or halfwidth full
    # stop, a one dot leader or a small form full
    # stop folds to "." yet compares as a different
    # hostname label, so it impersonates the dotted
    # spelling the same way a fullwidth letter does.
    return any(char in "\u2024\u3002\ufe52\uff0e\uff61" for char in value)


def _contains_slash_impostor(value: str) -> bool:
    # A fullwidth solidus, fraction or division
    # slash, box-drawing diagonal or slash operator
    # reads as "/" yet compares as a different
    # character, so it impersonates the slashed
    # spelling the same way a dot impostor does.
    # The fullwidth, fraction and division forms
    # already fail the endpoint parse below, but
    # the box-drawing and operator forms pass it,
    # so the check names them here instead of
    # letting one split an endpoint identity.
    return any(
        char in "\uff0f\u2044\u2215\u2571\u2572\u29f5\u29f6\u29f7\u29f8"
        for char in value
    )


def _contains_dash_impostor(value: str) -> bool:
    # Any dash punctuation other than the ASCII
    # hyphen-minus reads as "-" yet compares as a
    # different character, so it impersonates the
    # hyphenated spelling the same way a slash
    # impostor does: hyphen, non-breaking hyphen,
    # figure dash, en dash, em dash, horizontal bar,
    # two-em and three-em dashes, small em dash,
    # small hyphen and fullwidth hyphen-minus are
    # all dash punctuation. The minus sign is a
    # math symbol, not dash punctuation, and the
    # hyphen bullet is other punctuation, so both
    # are named explicitly. The small em dash and
    # small hyphen are small-form variants too and
    # already fail the compatibility check; they
    # are covered here so the dash verdict names
    # them where that check does not run first.
    return any(
        (unicodedata.category(char) == "Pd" and char != "-")
        or char in "\u2212\u2043"
        for char in value
    )


def _contains_underscore_impostor(value: str) -> bool:
    # A non-ASCII underscore reads as the
    # separator underscore in listings yet
    # compares as a different identity, so it
    # impersonates the underscored spelling the
    # same way a dash impostor does: any
    # connector punctuation other than the
    # ASCII underscore itself, plus the
    # double low line, which is other
    # punctuation yet reads as a doubled
    # underscore in listings. The ASCII
    # underscore stays valid.
    return any(
        (unicodedata.category(char) == "Pc" and char != "_")
        or char == "\u2017"
        for char in value
    )


def _contains_quote_impostor(value: str) -> bool:
    # A typographic quote, low quote,
    # modifier-letter apostrophe, prime,
    # guillemet, reversed quote, heavy
    # quote, Hebrew geresh or fullwidth
    # quote reads as the quote character
    # in listings yet compares as a
    # different identity, so it impersonates
    # the quoted spelling the same way an
    # underscore impostor does. Only the
    # typographic, low, modifier-letter,
    # guillemet, reversed, heavy, geresh
    # and fullwidth forms are listed; the
    # ASCII quotes stay valid.
    return any(
        char in "\u00ab\u00bb\u02b9\u02ba\u02bb\u02bc\u05f3\u05f4\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2032\u2033\u275b\u275c\u275d\u275e\u275f\u2760\u2e42\u301d\u301e\u301f\uff02\uff07"
        for char in value
    )


def _contains_asterisk_impostor(value: str) -> bool:
    # An asterisk-shaped symbol reads as the glob
    # wildcard in listings yet compares as a
    # different identity, so it impersonates the
    # wildcard spelling the same way a quote
    # impostor does. Only the asterisk-shaped
    # forms are listed, including the
    # fullwidth asterisk, which the fullwidth
    # check misses because it covers only
    # fullwidth letters and digits; the ASCII
    # asterisk stays valid.
    return any(
        char in "\u204e\u2217\u2731\uff0a"
        for char in value
    )


def _contains_parenthesis_impostor(value: str) -> bool:
    # A parenthesis-shaped ornament reads as the grouping
    # character in listings yet compares as a different
    # identity, so it impersonates the grouped spelling
    # the same way an asterisk impostor does. Only the
    # ornament, fullwidth and fullwidth white forms are
    # listed; the ASCII parentheses stay valid.
    return any(
        char in "\u2768\u2769\u27ee\u27ef\u2985\u2986\u2e28\u2e29\uff08\uff09\uff5f\uff60"
        for char in value
    )


def _contains_bracket_impostor(value: str) -> bool:
    # A bracket-shaped ornament reads as the grouping
    # character in listings yet compares as a different
    # identity, so it impersonates the grouped spelling
    # the same way a parenthesis impostor does. Only the
    # ornament, lenticular, tortoise-shell and fullwidth
    # forms are listed; the ASCII brackets stay valid.
    return any(
        char in "\u2772\u2773\u27e6\u27e7\u298b\u298c\u2e26\u2e27\u301a\u301b\uff3b\uff3d\u3010\u3011\u3014\u3015\u3016\u3017"
        for char in value
    )


def _contains_brace_impostor(value: str) -> bool:
    # A brace-shaped ornament reads as the expansion
    # character in listings yet compares as a different
    # identity, so it impersonates the expanded spelling
    # the same way a bracket impostor does. Only the
    # ornament and fullwidth forms are listed; the ASCII
    # braces stay valid.
    return any(
        char in "\u2774\u2775\u2983\u2984\uff5b\uff5d"
        for char in value
    )


def _contains_angle_impostor(value: str) -> bool:
    # An angle-shaped ornament reads as the redirection
    # bracket in listings yet compares as a different
    # identity, so it impersonates the redirected
    # spelling the same way a brace impostor does. Only
    # the ornament, CJK and mathematical forms are
    # listed, with the fullwidth angle brackets
    # that fold to the ASCII brackets; the ASCII
    # angle brackets stay valid.
    return any(
        char in "\u2039\u203a\u02c2\u02c3\u276e\u276f\u3008\u3009\u300a\u300b\u27e8\u27e9\u29fc\u29fd\uff1c\uff1e"
        for char in value
    )


def _contains_colon_impostor(value: str) -> bool:
    # A colon-shaped character reads as the port
    # separator in listings yet routes the request
    # to a different endpoint, so it impersonates
    # the stated endpoint the same way an angle
    # impostor does. Only the fullwidth, ratio,
    # Armenian full stop and vertical forms are
    # listed; the modifier-letter and small-form
    # colons are already named by the lookalike
    # and compatibility checks, and the ASCII
    # colon stays valid.
    return any(
        char in "\uff1a\u2236\u0589\ufe13"
        for char in value
    )


def _contains_semicolon_impostor(value: str) -> bool:
    # A semicolon-shaped character reads as the
    # parameter separator in listings yet routes
    # the request to a different endpoint, so it
    # impersonates the stated endpoint the same
    # way a colon impostor does. Only the
    # fullwidth, Arabic, Ethiopic, reversed, APL
    # and turned forms are listed; the ASCII
    # semicolon stays valid.
    return any(
        char in "\uff1b\u061b\u1364\u204f\u236e\u2e35"
        for char in value
    )


def _contains_pipe_impostor(value: str) -> bool:
    # A pipe-shaped character reads as the shell
    # pipe separator in listings yet routes the
    # request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a semicolon impostor does. Only the
    # fullwidth, divides, double vertical line,
    # light vertical bar, left vertical box line,
    # dental click and modifier-letter vertical
    # line forms are listed, and the dental click
    # and modifier-letter vertical lines are named
    # here as pipes instead of by the lookalike
    # check, which would call them Latin
    # Extended-B or spacing modifiers; the ASCII
    # pipe stays valid.
    return any(
        char in "\uff5c\u2223\u2016\u2758\u23b8\u01c0\u02c8\u02cc"
        for char in value
    )


def _contains_tilde_impostor(value: str) -> bool:
    # A tilde-shaped character reads as the home
    # directory marker in listings yet routes the
    # request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a pipe impostor does. Only the fullwidth,
    # tilde operator, reversed tilde, wavy
    # overline and combining tilde forms are
    # listed; the modifier-letter tilde is already
    # named by the lookalike check, and the ASCII
    # tilde stays valid.
    return any(
        char in "\uff5e\u223c\u223d\ufe4b\u0303"
        for char in value
    )


def _contains_caret_impostor(value: str) -> bool:
    # A caret-shaped character reads as the pattern
    # anchor in listings yet routes the request to
    # a different endpoint, so it impersonates the
    # stated endpoint the same way a tilde
    # impostor does. Only the fullwidth, caret and
    # up arrowhead forms are listed; the
    # modifier-letter carets are already named by
    # the lookalike check, and the ASCII caret
    # stays valid.
    return any(
        char in "\uff3e\u2038\u2303"
        for char in value
    )


def _contains_hash_impostor(value: str) -> bool:
    # A hash-shaped character reads as the fragment
    # marker in listings yet routes the request to
    # a different endpoint, so it impersonates the
    # stated endpoint the same way a caret impostor
    # does. Only the fullwidth, music sharp and
    # viewdata square forms are listed; the ASCII
    # hash stays valid.
    return any(
        char in "\uff03\u266f\u2317"
        for char in value
    )


def _contains_ampersand_impostor(value: str) -> bool:
    # An ampersand-shaped character reads as the
    # query separator in listings yet routes the
    # request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a hash impostor does. Only the fullwidth,
    # Tironian et and turned ampersand forms are
    # listed, and the turned ampersand is named
    # here as an ampersand instead of by the
    # compatibility check, which would call it a
    # letterlike symbol; the ASCII ampersand stays
    # valid.
    return any(
        char in "\uff06\u204a\u214b"
        for char in value
    )


def _contains_question_impostor(value: str) -> bool:
    # A question-shaped character reads as the query
    # marker in listings yet routes the request to
    # a different endpoint, so it impersonates the
    # stated endpoint the same way an ampersand
    # impostor does. Only the fullwidth, inverted,
    # double, question-exclamation and interrobang
    # forms are listed; the small form is already
    # named by the compatibility check, and the
    # ASCII question mark stays valid.
    return any(
        char in "\uff1f\u00bf\u2047\u2048\u203d"
        for char in value
    )


def _contains_exclamation_impostor(value: str) -> bool:
    # An exclamation-shaped character reads as the
    # history expansion mark in listings yet routes
    # the request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a question impostor does. Only the fullwidth,
    # inverted, double and exclamation-question
    # forms are listed; the small form is already
    # named by the compatibility check, and the
    # ASCII exclamation mark stays valid.
    return any(
        char in "\uff01\u00a1\u203c\u2049"
        for char in value
    )


def _contains_plus_impostor(value: str) -> bool:
    # A plus-shaped character reads as the joining
    # mark in listings yet routes the request to a
    # different endpoint, so it impersonates the
    # stated endpoint the same way an exclamation
    # impostor does. Only the fullwidth, squared,
    # heavy, heavy Greek cross and open centre
    # cross forms are listed; the superscript plus
    # is already named by the compatibility check,
    # and the ASCII plus stays valid.
    return any(
        char in "\uff0b\u229e\u2795\u271a\u271b"
        for char in value
    )


def _contains_cross_impostor(value: str) -> bool:
    # A cross-shaped character reads as the letter
    # x joining mark in listings yet routes the
    # request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a plus impostor does. Only the multiplication
    # sign, multiplication x, heavy multiplication
    # x, ballot x, heavy ballot x, vector or cross
    # product, heavy open centre cross and cross of
    # Jerusalem forms are listed; the heavy Greek
    # cross and open centre cross are already named
    # as pluses, and the ASCII letter x stays valid.
    return any(
        char in "\u00d7\u2715\u2716\u2717\u2718\u2a2f\u271c\u2629"
        for char in value
    )


def _contains_division_impostor(value: str) -> bool:
    # A division-shaped character reads as the slash
    # separator in listings yet routes the request
    # to a different endpoint, so it impersonates
    # the stated endpoint the same way a cross
    # impostor does. Only the division sign and
    # long division forms are listed; the fullwidth
    # solidus and division slash are already named
    # by the slash check, and the ASCII slash stays
    # valid.
    return any(
        char in "\u00f7\u27cc"
        for char in value
    )


def _contains_grave_impostor(value: str) -> bool:
    # A grave-shaped character reads as the shell
    # substitution backtick in listings yet routes
    # the request to a different endpoint, so it
    # impersonates the stated endpoint the same way
    # a division impostor does. Only the fullwidth
    # and reversed prime forms are listed; the
    # modifier-letter grave accents are already
    # named by the lookalike check, and the ASCII
    # backtick stays valid.
    return any(
        char in "\uff40\u2035"
        for char in value
    )


def _contains_comma_impostor(value: str) -> bool:
    # A comma-shaped character reads as the list
    # separator in listings yet routes the request
    # to a different endpoint, so it impersonates
    # the stated endpoint the same way a semicolon
    # impostor does. Only the fullwidth,
    # ideographic, Arabic, halfwidth ideographic,
    # turned and raised forms are listed; the
    # small-form commas are already named by the
    # compatibility check and the single low-9
    # quote by the quote check, the vertical
    # presentation forms are vertical variants
    # rather than comma shapes in listings, and
    # the ASCII comma stays valid.
    return any(
        char in "\uff0c\u3001\u060c\uff64\u2e32\u2e34"
        for char in value
    )


def _contains_dollar_impostor(value: str) -> bool:
    # A dollar-shaped character reads as the currency
    # marker in listings yet routes the request to a
    # different endpoint, so it impersonates the
    # stated endpoint the same way a grave impostor
    # does. Only the fullwidth form is listed; the
    # small dollar is already named by the
    # compatibility check, and the ASCII dollar sign
    # stays valid.
    return any(
        char in "\uff04"
        for char in value
    )


def _contains_percent_impostor(value: str) -> bool:
    # A percent-shaped character reads as the format
    # marker in listings yet routes the request to a
    # different endpoint, so it impersonates the
    # stated endpoint the same way a dollar impostor
    # does. Only the fullwidth, Arabic percent, per
    # mille and per ten thousand forms are listed;
    # the small percent is already named by the
    # compatibility check, and the ASCII percent sign
    # stays valid.
    return any(
        char in "\uff05\u066a\u2030\u2031"
        for char in value
    )


def _contains_equals_impostor(value: str) -> bool:
    # An equals-shaped character reads as the assignment
    # separator in listings yet routes the request to a
    # different endpoint, so it impersonates the stated
    # endpoint the same way a percent impostor does.
    # Only the fullwidth, almost equal, identical,
    # double horizontal and double-colon-equal and two or three consecutive equals
    # forms are listed; the small equals is already
    # named by the compatibility check, and the ASCII
    # equals sign stays valid.
    return any(
        char in "\uff1d\u2248\u2261\u2550\u2a74\u2a75\u2a76"
        for char in value
    )


def _contains_at_impostor(value: str) -> bool:
    # An at-shaped character reads as the mention
    # marker in listings yet routes the request to a
    # different endpoint, so it impersonates the
    # stated endpoint the same way an equals impostor
    # does. Only the fullwidth form is listed; the
    # small commercial at is already named by the
    # compatibility check, and the ASCII commercial
    # at stays valid.
    return any(
        char in "\uff20"
        for char in value
    )


def _contains_backslash_impostor(value: str) -> bool:
    # A backslash-shaped character reads as the path
    # separator in listings yet routes the request
    # to a different endpoint, so it impersonates the
    # stated endpoint the same way an at-sign impostor
    # does. Only the fullwidth and set minus forms are
    # listed; the small reverse solidus is already
    # named by the compatibility check and the reverse
    # solidus operator and box diagonal by the slash
    # check, and the ASCII backslash stays valid.
    return any(
        char in "\uff3c\u2216"
        for char in value
    )


def _contains_decomposed(value: str) -> bool:
    # A decomposed spelling (a base letter beside
    # its combining mark) renders as the composed
    # spelling in listings yet compares as a
    # different identity, so it impersonates the
    # composed spelling the same way a lookalike
    # letter does. Every other trainer identity
    # folds to NFC before comparing; a spelling
    # with no composed form is already NFC, so
    # only spellings that have one are rejected.
    return unicodedata.normalize("NFC", value) != value


def _compatibility_impostor_family(value: str) -> str | None:
    # A halfwidth Katakana form, small form variant,
    # CJK radical, Kangxi radical, enclosed letter or
    # digit, enclosed CJK form, squared Latin
    # abbreviation, vertical presentation form,
    # mathematical alphanumeric, Roman numeral,
    # superscript or subscript, ordinal indicator,
    # ligature, letterlike symbol or squared letter
    # reads as the plain spelling in listings yet
    # compares as a different identity, so it
    # impersonates the plain spelling the same way a
    # fullwidth letter does.
    # The family name is returned so the verdict names
    # which form was found, as project identities do.
    for char in value:
        if _contains_dash_impostor(char):
            # A small-form dash (U+FE58/U+FE63) is both
            # a small form variant and a dash: the dash
            # check below names it as a dash, so this
            # check skips it here instead of claiming
            # it first with the wrong reason, the way
            # project identities already order the dash
            # check before this one.
            continue
        if _contains_dot_impostor(char):
            # A small-form full stop (U+FE52) is both
            # a small form variant and a dot: the dot
            # check below names it as a dot, so this
            # check skips it here instead of claiming
            # it first with the wrong reason, the way
            # it already skips the small-form dashes.
            continue
        if _contains_ampersand_impostor(char):
            # A turned ampersand (U+214B) is both
            # a letterlike symbol and an ampersand:
            # the ampersand check below names it as
            # an ampersand, so this check skips it
            # here instead of claiming it first with
            # the wrong reason, the way it already
            # skips the small-form dashes and dots.
            continue
        if _contains_colon_impostor(char):
            # A vertical colon (U+FE13) is both a
            # vertical presentation form and a colon:
            # the colon check below names it as a
            # colon, so this check skips it here
            # instead of claiming it first with the
            # wrong reason, the way it already skips
            # the small-form dashes and dots.
            continue
        if _contains_underscore_impostor(char):
            # A CJK vertical low line (U+FE33/U+FE34,
            # U+FE4D-U+FE4F) is both a CJK vertical
            # form and an underscore: the underscore
            # check below names it as an underscore,
            # so this check skips it here instead of
            # claiming it first with the wrong reason,
            # the way it already skips the dashes.
            continue
        if _contains_tilde_impostor(char):
            # A wavy overline (U+FE4B) is both a CJK
            # vertical form and a tilde: the tilde
            # check below names it as a tilde, so
            # this check skips it here instead of
            # claiming it first with the wrong reason.
            continue
        if "\uff66" <= char <= "\uff9d":
            return "halfwidth Katakana"
        if "\ufe50" <= char <= "\ufe6b":
            return "small form variant"
        if "\u2e80" <= char <= "\u2eff":
            return "CJK radical supplement"
        if "\u2f00" <= char <= "\u2fdf":
            return "Kangxi radical"
        if "\u2460" <= char <= "\u24ff":
            return "enclosed"
        if "\U0001d400" <= char <= "\U0001d7ff":
            return "mathematical"
        if "\u2160" <= char <= "\u2188":
            return "Roman numeral"
        if (
            char in "\u00b2\u00b3\u00b9"
            or "\u2070" <= char <= "\u209f"
            or "\u1d2c" <= char <= "\u1d6a"
        ):
            return "superscript or subscript"
        if char in "\u00aa\u00ba":
            return "ordinal indicator"
        if "\ufb00" <= char <= "\ufb06":
            return "ligature"
        if "\u2100" <= char <= "\u214f":
            return "letterlike symbol"
        if (
            "\U0001f12b" <= char <= "\U0001f12e"
            or "\U0001f130" <= char <= "\U0001f14f"
            or "\U0001f16a" <= char <= "\U0001f16c"
            or char == "\U0001f190"
        ):
            return "squared"
        if "\u3200" <= char <= "\u32ff":
            # The enclosed check above stops at the
            # enclosed alphanumerics block, and circled
            # numbers past twenty fold only to digits,
            # so no other check here ever sees them, as
            # project identities already reject them.
            return "enclosed CJK"
        if (
            "\u3371" <= char <= "\u337a"
            or "\u3380" <= char <= "\u33df"
            or char == "\u33ff"
        ):
            # A squared Latin abbreviation folds only
            # to plain letters or digits, and the
            # squared checks above stop at the enclosed
            # supplement ranges, as project identities
            # already reject them.
            return "squared Latin abbreviation"
        if "\ufe10" <= char <= "\ufe19":
            # A vertical presentation form folds only
            # to ideographic punctuation, lenticular
            # brackets or dots, so no other check here
            # ever sees it, as project identities
            # already reject them. The vertical colon
            # is skipped above so the colon check
            # names it as a colon.
            return "vertical presentation form"
        if "\U0001f100" <= char <= "\U0001f10a":
            # An enclosed supplement digit folds
            # only to a digit with a full stop or
            # comma, so the enclosed check above
            # (which stops at the enclosed
            # alphanumerics block) never sees it,
            # as project identities already
            # reject it.
            return "enclosed supplement digit"
        if "\U0001f10b" <= char <= "\U0001f10d":
            # A circled zero variant sits just
            # past the enclosed supplement digit
            # range above, so that check never
            # sees it either, as project
            # identities already reject it.
            return "enclosed supplement zero"
        if "\U0001f110" <= char <= "\U0001f129":
            # A parenthesized Latin letter folds
            # only to a bracketed plain letter,
            # so no other check here ever sees
            # it, as project identities already
            # reject it.
            return "parenthesized Latin"
        if "\U0001fbf0" <= char <= "\U0001fbf9":
            # A segmented digit folds only to
            # the plain digit, so no other check
            # here ever sees it, as project
            # identities already reject it.
            return "segmented digit"
        if "\ufe30" <= char <= "\ufe4f":
            # A CJK vertical form folds only to
            # the punctuation or line it stands
            # for, and the vertical check above
            # stops at the vertical forms block,
            # as project identities already
            # reject it. The low-line and wavy
            # forms are skipped above so the
            # underscore and tilde checks still
            # name them.
            return "CJK vertical form"
        if char in "\u2025\u2026\u22ef":
            # An ellipsis-shaped symbol reads as
            # the repeated dot separator yet
            # carries no ASCII dot, so the dot
            # check below never sees it, as
            # project identities already reject
            # it.
            return "ellipsis"
        if "\u2776" <= char <= "\u2793":
            # A dingbat circled digit reads as the
            # plain digit in listings yet compares
            # as a different identity, and the
            # enclosed check above stops at the
            # enclosed alphanumerics block, as
            # project identities already reject it.
            return "dingbat circled"
        if "\U0001f150" <= char <= "\U0001f169":
            # A negative circled letter reads as
            # the plain letter in listings yet
            # compares as a different identity,
            # and the squared check above ends
            # before this range, as project
            # identities already reject it.
            return "negative circled"
        if "\U0001f170" <= char <= "\U0001f189":
            # A negative squared letter reads as
            # the plain letter in listings yet
            # compares as a different identity,
            # past the negative circled range
            # above, as project identities
            # already reject it.
            return "negative squared"
        if "\U0001f18a" <= char <= "\U0001f18f":
            # A negative squared abbreviation
            # reads as the plain letters it
            # stands for, past the negative
            # squared range above, as project
            # identities already reject it.
            return "negative squared abbreviation"
        if "\U0001f191" <= char <= "\U0001f1ac":
            # A squared word reads as the plain
            # letters it stands for, past the
            # negative squared abbreviation range
            # above (the squared check above names
            # only U+1F190 from this block), as
            # project identities already reject it.
            return "squared word"
        if "\U0001f1e6" <= char <= "\U0001f1ff":
            # A regional indicator letter reads
            # as the plain letter in listings yet
            # compares as a different identity,
            # past the squared word range above,
            # as project identities already
            # reject it.
            return "regional indicator"
        if char == "\U0001f12a":
            # A tortoise shell bracketed letter
            # reads as the plain letter, and the
            # squared check above starts at
            # U+1F12B, one past it, as project
            # identities already reject it.
            return "enclosed supplement letter"
        if char in "\u00bc\u00bd\u00be" or "\u2150" <= char <= "\u215e":
            # A vulgar fraction reads as the
            # plain digit slash digit spelling
            # in listings yet compares as a
            # different identity, and no other
            # check here names it, as project
            # identities already reject it.
            return "fraction"
        if "\ufb13" <= char <= "\ufb4f":
            # A presentation form reads as the
            # plain letters it stands for, and
            # the ligature check above stops at
            # the Latin forms, as project
            # identities already reject it.
            return "presentation form"
        if "\ufb50" <= char <= "\ufdff" or "\ufe70" <= char <= "\ufeff":
            # An Arabic presentation form reads
            # as the plain Arabic letter or
            # ligature it stands for, past the
            # presentation form range above, as
            # project identities already reject
            # it. The invisible check at each
            # identity site runs first, so the
            # byte order mark U+FEFF still fails
            # as invisible, not as this family.
            return "arabic presentation form"
        if unicodedata.category(char) == "Me":
            # A combining enclosing mark wraps
            # the letter or digit before it in a
            # circle, square or keycap, so the
            # pair reads as the enclosed spelling
            # yet compares as a different
            # identity, as project identities
            # already reject it.
            return "enclosing mark"
        if unicodedata.category(char) == "Nd" and char not in "0123456789":
            # A non-ASCII decimal digit reads as
            # the plain digit in listings yet
            # compares as a different identity,
            # and the fullwidth and mathematical
            # checks above name their own digits
            # first, as project identities
            # already reject the rest. The ASCII
            # digits stay valid.
            return "non-ASCII digit"
        if char in "\u00b7\u2022\u2027\u22c5\u30fb":
            # A bullet-shaped symbol reads as the
            # dot separator in listings yet
            # compares as a different identity,
            # and the dot check never sees a
            # spelling with no ASCII dot, as
            # project identities already reject
            # it.
            return "bullet"
        if char in "\u2605\u2606\u2726\u2727\u2732\u2733\u2734\u2735":
            # A star-shaped symbol reads as the
            # asterisk glob wildcard in listings
            # yet compares as a different
            # identity, as project identities
            # already reject it.
            return "star"
        if char in "\u2610\u2611\u2612\u2713\u2714\u2717\u2718" and not _contains_cross_impostor(char):
            # A check-shaped symbol reads as a
            # passed or failed status marker in
            # listings yet compares as a
            # different identity, as project
            # identities already reject it. The
            # ballot crosses keep the cross
            # reason the site check names.
            return "check"
        if char in "\u2190\u2191\u2192\u2193\u21d0\u21d2":
            # An arrow-shaped symbol reads as a
            # flow or redirect marker in
            # listings yet compares as a
            # different identity, as project
            # identities already reject it.
            return "arrow"
        if char in "\u25a0\u25b2\u25cf\u25c6":
            # A geometric shape reads as a
            # decorative badge in listings yet
            # compares as a different identity,
            # as project identities already
            # reject it.
            return "geometric"
        if char in "\u2661\u2665\u2764":
            # A heart-shaped symbol reads as an
            # endorsement marker in listings yet
            # compares as a different identity,
            # as project identities already
            # reject it.
            return "heart"
        if char in "\uffe0\uffe1\uffe5\u20a8":
            # A fullwidth currency sign reads as
            # the plain sign in listings yet
            # compares as a different identity,
            # past the fullwidth range the site
            # check names, as project identities
            # already reject it; the rupee sign
            # folds to the plain letters Rs, so
            # no letter check ever sees it. The
            # fullwidth dollar still fails as a
            # dollar.
            return "currency"
    return None


def _lookalike_letter_family(value: str) -> str | None:
    # A small capital, phonetic extension, IPA
    # extension, spacing modifier, modifier tone or
    # Latin Extended letter reads as the plain Latin
    # letter it resembles in listings yet compares as
    # a different identity, so it impersonates the
    # plain spelling the same way a lookalike letter
    # does. These spellings never fold to plain
    # letters, so the compatibility check above never
    # sees them, as project identities already reject
    # them. The family name is returned so the verdict
    # names which form was found, as project identities do.
    for char in value:
        if _contains_quote_impostor(char):
            # A modifier-letter apostrophe or prime
            # (U+02B9/U+02BA/U+02BB/U+02BC) is both a spacing
            # modifier and a quote: the quote check
            # below names it as a quote, so this
            # check skips it here instead of claiming
            # it first with the wrong reason, the way
            # the compatibility check already skips
            # the small-form dashes and dots.
            continue
        if _contains_angle_impostor(char):
            # A modifier-letter arrowhead (U+02C2/U+02C3) is both a spacing
            # modifier and an angle bracket: the angle check below names it
            # as an angle, so this check skips it here instead of claiming
            # it first with the wrong reason, the way it already skips the
            # modifier-letter quotes.
            continue
        if _contains_pipe_impostor(char):
            # A dental click (U+01C0) or a
            # modifier-letter vertical line
            # (U+02C8/U+02CC) is both a spacing
            # modifier or Latin Extended letter
            # and a pipe: the pipe check below
            # names it as a pipe, so this check
            # skips it here instead of claiming
            # it first with the wrong reason, the
            # way it already skips the
            # modifier-letter quotes and angles.
            continue
        if "\u0100" <= char <= "\u017f":
            return "Latin Extended-A"
        if "\u0180" <= char <= "\u024f":
            return "Latin Extended-B"
        if "\u0250" <= char <= "\u02af":
            return "IPA extension"
        if "\u02b0" <= char <= "\u02ff":
            return "spacing modifier"
        if "\u1d00" <= char <= "\u1d2b":
            return "small capital"
        if "\u1d6b" <= char <= "\u1d7f":
            return "phonetic extension"
        if "\u1d80" <= char <= "\u1d9f":
            return "phonetic extension supplement"
        if "\u1da0" <= char <= "\u1dbf":
            return "modifier letter supplement"
        if "\u1e00" <= char <= "\u1eff":
            return "Latin Extended Additional"
        if "\u2c60" <= char <= "\u2c7f":
            return "Latin Extended-C"
        if "\ua700" <= char <= "\ua71f":
            return "modifier tone"
        if "\ua720" <= char <= "\ua7ff":
            return "Latin Extended-D"
        if "\uab30" <= char <= "\uab6f":
            return "Latin Extended-E"
        if "\U00010780" <= char <= "\U000107ba":
            return "Latin Extended-F"
        if "\U0001df00" <= char <= "\U0001dfff":
            return "Latin Extended-G"
    return None


@dataclass
class EvalCase:
    case_id: str
    prompt: str
    expected_contains: list[str]
    intent: str = "unknown"


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A JSON object carrying the same key twice keeps only
    # the last value under a plain decode, so an earlier
    # id or prompt would vanish silently: fail loudly
    # instead of evaluating a case nobody wrote.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"JSON object repeats key: {key}")
        decoded[key] = value
    return decoded


def load_dataset(path: str | Path) -> list[EvalCase]:
    if not isinstance(path, (str, os.PathLike)) or not isinstance(
        os.fspath(path), str
    ):
        # A non-path argument is a caller error: name it
        # with the dataset verdict instead of leaking a
        # raw TypeError from Path(), as the weights-path
        # counter already names its non-path items.
        raise ValueError("Dataset path must be a string or path")
    dataset_path = Path(path)
    try:
        # A FIFO stats as size zero, passes the limit
        # and then blocks the read forever: only a
        # regular file can be a dataset, as with the
        # weights loader. A missing path still fails
        # at stat with the cannot-read verdict below.
        info = dataset_path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Dataset is not a regular file: {dataset_path}")
        if info.st_size > MAX_DATASET_BYTES:
            raise ValueError(f"Dataset exceeds the {MAX_DATASET_BYTES}-byte limit")
        lines = dataset_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read dataset: {exc}") from exc
    except UnicodeError as exc:
        raise ValueError("Dataset must be valid UTF-8 JSONL") from exc

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if len(line.encode("utf-8")) > MAX_DATASET_LINE_BYTES:
            raise ValueError(f"Line {line_number} exceeds the per-line size limit")
        try:
            raw = json.loads(line, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL on line {line_number}") from exc
        except RecursionError as exc:
            # A line nested past the decoder limit must
            # fail with the line verdict, not leak a
            # RecursionError crash, as with weights JSON.
            raise ValueError(f"Invalid JSONL on line {line_number}") from exc
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Line {line_number} must contain a JSON object")
        case_id, prompt = raw.get("id"), raw.get("prompt")
        if not isinstance(case_id, str) or not case_id.strip() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Line {line_number} requires non-empty string fields id and prompt")
        if any(0xD800 <= ord(char) <= 0xDFFF for char in prompt):
            # The prompt is evaluated text and may carry
            # newlines, but a lone surrogate (a "\ud800"
            # escape in the JSONL) has no UTF-8 encoding:
            # it loaded cleanly, then the split write
            # back to JSONL failed with a raw codec
            # error and no files, as the endpoint and
            # local responders already refuse such a
            # prompt by name. Other invisible text stays.
            raise ValueError(
                f"Line {line_number}: prompt must not contain lone surrogates"
            )
        # Invisible characters are invisible
        # in every listing, so an id carrying one can
        # impersonate a clean id while comparing as a
        # different case: reject them in the id. The
        # prompt is evaluated text, not an identity,
        # and may legitimately carry newlines.
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain invisible characters"
            )
        # A blank-rendering character shows as
        # nothing in listings yet compares as a
        # different case, so it impersonates the
        # clean id the same way an invisible
        # character does above.
        if any(_is_blank_rendering(char) for char in case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain unassigned or private-use characters"
            )
        if _contains_orphan_mark(case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain orphan combining marks"
            )
        # A Cyrillic lookalike letter reads as
        # the Latin letter or digit it resembles
        # in listings yet compares as a different
        # case, so it impersonates the clean id
        # while comparing as a different case,
        # as an invisible character does above.
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain Cyrillic lookalike impersonator characters"
            )
        # A Greek lookalike letter reads as the
        # Latin letter it resembles in listings
        # yet compares as a different case, so
        # it impersonates the clean id the same
        # way.
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain Greek lookalike impersonator characters"
            )
        # A fullwidth letter or digit reads as the
        # ASCII letter or digit in listings yet
        # compares as a different case, so it
        # impersonates the clean id the same way.
        if _contains_fullwidth(case_id):
            raise ValueError(
                f"Line {line_number}: id must not contain fullwidth impersonator characters"
            )
        # A compatibility-folding form reads as the
        # plain spelling in listings yet compares as
        # a different case, so it impersonates the
        # clean id the same way.
        family = _compatibility_impostor_family(case_id)
        if family is not None:
            raise ValueError(
                f"Line {line_number}: id must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(case_id)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"Line {line_number}: id must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(case_id):
            # A dot-shaped character reads as the dot
            # separator in listings yet compares as a
            # different case, so it impersonates the
            # clean id the same way a lookalike letter
            # does.
            raise ValueError(
                f"Line {line_number}: id must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(case_id):
            # A slash-shaped character reads as the
            # slash separator in listings yet compares
            # as a different case, so it impersonates
            # the clean id the same way a dot impostor
            # does.
            raise ValueError(
                f"Line {line_number}: id must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(case_id):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet compares
            # as a different case, so it impersonates
            # the clean id the same way a slash
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(case_id):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(case_id):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(case_id):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(case_id):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(case_id):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(case_id):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(case_id):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(case_id):
            # A colon-shaped character reads as the port separator in
            # listings yet compares as a different identity, so it
            # impersonates the colon spelling the same way an angle impostor
            # does.
            raise ValueError(
                f"Line {line_number}: id must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(case_id):
            # A semicolon-shaped character reads as the parameter
            # separator in listings yet compares as a different identity,
            # so it impersonates the semicolon spelling the same way a
            # colon impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(case_id):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way an angle impostor
            # does.
            raise ValueError(
                f"Line {line_number}: id must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(case_id):
            # A pipe-shaped character reads as the shell pipe separator
            # in listings yet compares as a different identity, so it
            # impersonates the piped spelling the same way an angle
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(case_id):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a pipe
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(case_id):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(case_id):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(case_id):
            # An ampersand-shaped character reads as the query separator
            # in listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way a hash
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(case_id):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(case_id):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(case_id):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(case_id):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity, so
            # it impersonates the crossed spelling the same way a plus
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain cross impersonator characters"
            )
        if _contains_division_impostor(case_id):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain division impersonator characters"
            )
        if _contains_grave_impostor(case_id):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different identity,
            # so it impersonates the quoted spelling the same way a
            # division impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(case_id):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                f"Line {line_number}: id must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(case_id):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(case_id):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain equals impersonator characters"
            )
        if _contains_at_impostor(case_id):
            # An at-sign-shaped character reads as the mention marker in
            # listings yet compares as a different identity, so it
            # impersonates the mentioned spelling the same way an equals
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(case_id):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in case_id):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # compares as a different case, so it
            # impersonates the clean id the same way a
            # slash impostor does. Plain spaces stay
            # valid: multi-word ids use them.
            raise ValueError(
                f"Line {line_number}: id must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(case_id):
            # A decomposed spelling renders as the
            # composed spelling in listings yet compares
            # as a different case, so it impersonates
            # the clean id the same way a whitespace
            # impostor does.
            raise ValueError(
                f"Line {line_number}: id must not contain decomposed impersonator characters"
            )
        # Ids compare case-folded, as catalog model ids
        # do: "Case-1" beside "case-1" is one case listed
        # twice, not two cases. Internal whitespace runs
        # fold too, as expected phrases below already do:
        # "case 1" beside "case  1" is the same disguise.
        folded_id = " ".join(unicodedata.normalize("NFC", case_id).split()).casefold()
        if folded_id in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate case id {case_id!r}")
        seen_ids.add(folded_id)
        expected = raw.get("expected_contains", [])
        if not isinstance(expected, list) or not expected or any(not isinstance(item, str) or not item.strip() for item in expected):
            raise ValueError(f"Line {line_number}: expected_contains must be a non-empty list of non-empty strings")
        if any(
            0xD800 <= ord(char) <= 0xDFFF
            for item in expected
            for char in item
        ):
            # A lone-surrogate phrase can never match a
            # real output and lands in the matched and
            # missing lists no report write can encode,
            # as scoring already refuses it: the loader
            # names its line instead of loading a case
            # that only fails when it is scored or split.
            raise ValueError(
                f"Line {line_number}: expected_contains must not contain lone surrogates"
            )
        # Fold internal whitespace runs too: "new  york"
        # and "new york" are the same expectation, and
        # scoring already matches them alike.
        folded = [" ".join(unicodedata.normalize("NFC", item).split()).casefold() for item in expected]
        if len(set(folded)) != len(folded):
            raise ValueError(f"Line {line_number}: expected_contains must not contain duplicate phrases")
        intent = "unknown"
        # The intent aliases name one field: two aliases
        # carrying different values state two intents for
        # one case, and silently keeping the first would
        # evaluate the case against an intent its author
        # may not have meant. Agreeing aliases are one
        # intent stated twice and load as that intent.
        stated_intents: set[str] = set()
        for field in ("intent", "module", "route", "expected_intent", "expected_route"):
            if field in raw:
                value = raw[field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Line {line_number}: {field} must be a non-empty string")
                if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value):
                    # An intent is an identity matched
                    # across reports: an invisible
                    # character splits one intent into
                    # two groups nobody can tell apart
                    # in a listing, as with case ids.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain invisible characters"
                    )
                if any(_is_blank_rendering(char) for char in value):
                    # A blank-rendering character shows
                    # as nothing in listings yet compares
                    # as a different intent, so it splits
                    # one intent into two groups the same
                    # way.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain blank-rendering characters"
                    )
                if _contains_unassigned_or_private_use(value):
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain unassigned or private-use characters"
                    )
                if _contains_orphan_mark(value):
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain orphan combining marks"
                    )
                if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in value):
                    # A Cyrillic lookalike letter reads
                    # as the Latin letter or digit it
                    # resembles in listings yet compares
                    # as a different intent, so it splits
                    # one intent into two groups nobody
                    # can tell apart, as an invisible
                    # character does above.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain Cyrillic lookalike impersonator characters"
                    )
                if any(char in _GREEK_LOOKALIKE_LETTERS for char in value):
                    # A Greek lookalike letter reads as
                    # the Latin letter it resembles in
                    # listings yet compares as a different
                    # intent, so it splits one intent
                    # into two groups the same way.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain Greek lookalike impersonator characters"
                    )
                if _contains_fullwidth(value):
                    # A fullwidth letter or digit reads
                    # as the ASCII letter or digit in
                    # listings yet compares as a different
                    # intent, so it splits one intent
                    # into two groups the same way.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain fullwidth impersonator characters"
                    )
                family = _compatibility_impostor_family(value)
                if family is not None:
                    # A compatibility-folding form reads
                    # as the plain spelling in listings
                    # yet compares as a different intent,
                    # so it splits one intent into two
                    # groups the same way.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain {family} impersonator characters"
                    )
                family = _lookalike_letter_family(value)
                if family is not None:
                    # A lookalike letter reads as the plain
                    # Latin letter it resembles in listings yet
                    # compares as a different identity, so it
                    # impersonates the plain spelling the same
                    # way a compatibility-folding form does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain {family} impersonator characters"
                    )
                if _contains_dot_impostor(value):
                    # A dot-shaped character reads as the dot
                    # separator in listings yet compares as a
                    # different intent, so it splits one intent
                    # into two groups the same way a lookalike
                    # letter does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain dot impersonator characters"
                    )
                if _contains_slash_impostor(value):
                    # A slash-shaped character reads as the
                    # slash separator in listings yet compares
                    # as a different intent, so it splits one
                    # intent into two groups the same way a
                    # dot impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain slash impersonator characters"
                    )
                if _contains_dash_impostor(value):
                    # A dash-shaped character reads as the
                    # hyphen separator in listings yet compares
                    # as a different intent, so it splits one
                    # intent into two groups the same way a
                    # slash impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain dash impersonator characters"
                    )
                if _contains_underscore_impostor(value):
                    # A non-ASCII underscore reads as the
                    # separator underscore in listings yet
                    # compares as a different identity, so it
                    # impersonates the underscored spelling
                    # the same way a dash impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain underscore impersonator characters"
                    )
                if _contains_quote_impostor(value):
                    # A typographic quote reads as the quote
                    # character in listings yet compares as a
                    # different identity, so it impersonates
                    # the quoted spelling the same way an
                    # underscore impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain quote impersonator characters"
                    )
                if _contains_asterisk_impostor(value):
                    # An asterisk-shaped symbol reads as the glob
                    # wildcard in listings yet compares as a
                    # different identity, so it impersonates the
                    # wildcard spelling the same way a quote
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain asterisk impersonator characters"
                    )
                if _contains_parenthesis_impostor(value):
                    # A parenthesis-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way an asterisk
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain parenthesis impersonator characters"
                    )
                if _contains_bracket_impostor(value):
                    # A bracket-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way a parenthesis
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain bracket impersonator characters"
                    )
                if _contains_brace_impostor(value):
                    # A brace-shaped ornament reads as the expansion
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # expanded spelling the same way a bracket
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain brace impersonator characters"
                    )
                if _contains_angle_impostor(value):
                    # An angle-shaped ornament reads as the redirection
                    # bracket in listings yet compares as a
                    # different identity, so it impersonates the
                    # redirected spelling the same way a brace
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain angle impersonator characters"
                    )
                if _contains_colon_impostor(value):
                    # A colon-shaped character reads as the port separator in
                    # listings yet compares as a different identity, so it
                    # impersonates the colon spelling the same way an angle impostor
                    # does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain colon impersonator characters"
                    )
                if _contains_semicolon_impostor(value):
                    # A semicolon-shaped character reads as the parameter
                    # separator in listings yet compares as a different identity,
                    # so it impersonates the semicolon spelling the same way a
                    # colon impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain semicolon impersonator characters"
                    )
                if _contains_comma_impostor(value):
                    # A comma-shaped character reads as the list separator in
                    # listings yet compares as a different identity, so it
                    # impersonates the comma spelling the same way an angle impostor
                    # does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain comma impersonator characters"
                    )
                if _contains_pipe_impostor(value):
                    # A pipe-shaped character reads as the shell pipe
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the piped spelling
                    # the same way an angle impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain pipe impersonator characters"
                    )
                if _contains_tilde_impostor(value):
                    # A tilde-shaped character reads as the home
                    # directory marker in listings yet compares as a
                    # different identity, so it impersonates the tilded
                    # spelling the same way a pipe impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain tilde impersonator characters"
                    )
                if _contains_caret_impostor(value):
                    # A caret-shaped character reads as the pattern
                    # anchor in listings yet compares as a different
                    # identity, so it impersonates the anchored spelling
                    # the same way a tilde impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain caret impersonator characters"
                    )
                if _contains_hash_impostor(value):
                    # A hash-shaped character reads as the fragment
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the hashed spelling
                    # the same way a caret impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain hash impersonator characters"
                    )
                if _contains_ampersand_impostor(value):
                    # An ampersand-shaped character reads as the query
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the joined spelling
                    # the same way a hash impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain ampersand impersonator characters"
                    )
                if _contains_question_impostor(value):
                    # A question-shaped character reads as the query
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the questioned
                    # spelling the same way an ampersand impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain question impersonator characters"
                    )
                if _contains_exclamation_impostor(value):
                    # An exclamation-shaped character reads as the
                    # history expansion mark in listings yet compares as
                    # a different identity, so it impersonates the
                    # exclaimed spelling the same way a question
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain exclamation impersonator characters"
                    )
                if _contains_plus_impostor(value):
                    # A plus-shaped character reads as the joining mark
                    # in listings yet compares as a different identity,
                    # so it impersonates the joined spelling the same
                    # way an exclamation impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain plus impersonator characters"
                    )
                if _contains_cross_impostor(value):
                    # A cross-shaped character reads as the letter x
                    # joining mark in listings yet compares as a
                    # different identity, so it impersonates the crossed
                    # spelling the same way a plus impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain cross impersonator characters"
                    )
                if _contains_division_impostor(value):
                    # A division-shaped character reads as the slash
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the divided spelling
                    # the same way a cross impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain division impersonator characters"
                    )
                if _contains_grave_impostor(value):
                    # A grave-shaped character reads as the shell
                    # substitution backtick in listings yet compares as
                    # a different identity, so it impersonates the
                    # quoted spelling the same way a division impostor
                    # does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain grave impersonator characters"
                    )
                if _contains_dollar_impostor(value):
                    # A dollar-shaped character reads as the currency marker in
                    # listings yet compares as a different identity, so it
                    # impersonates the dollar spelling the same way a grave impostor
                    # does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain dollar impersonator characters"
                    )
                if _contains_percent_impostor(value):
                    # A percent-shaped character reads as the format marker in
                    # listings yet compares as a different identity, so it
                    # impersonates the percent spelling the same way a dollar
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain percent impersonator characters"
                    )
                if _contains_equals_impostor(value):
                    # An equals-shaped character reads as the assignment separator in
                    # listings yet compares as a different identity, so it
                    # impersonates the assigned spelling the same way a percent
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain equals impersonator characters"
                    )
                if _contains_at_impostor(value):
                    # An at-sign-shaped character reads as the mention marker in
                    # listings yet compares as a different identity, so it
                    # impersonates the mentioned spelling the same way an equals
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain at-sign impersonator characters"
                    )
                if _contains_backslash_impostor(value):
                    # A backslash-shaped character reads as the path separator in
                    # listings yet compares as a different identity, so it
                    # impersonates the pathed spelling the same way an at-sign
                    # impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain backslash impersonator characters"
                    )
                if any(char.isspace() and char != " " for char in value):
                    # A non-plain-space whitespace character
                    # renders as a plain space in listings yet
                    # compares as a different intent, so it
                    # splits one intent into two groups the
                    # same way a slash impostor does. Plain
                    # spaces stay valid: multi-word intents
                    # use them.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain whitespace impersonator characters"
                    )
                if _contains_decomposed(value):
                    # A decomposed spelling renders as the
                    # composed spelling in listings yet compares
                    # as a different intent, so it splits one
                    # intent into two groups the same way a
                    # whitespace impostor does.
                    raise ValueError(
                        f"Line {line_number}: {field} must not contain decomposed impersonator characters"
                    )
                stated_intents.add(" ".join(unicodedata.normalize("NFC", value).split()).casefold())
                if intent == "unknown":
                    # Store the folded form, not the raw
                    # spelling: aliases that agree only
                    # under folding ("Chat" beside "chat")
                    # are one intent, and keeping the raw
                    # case would split that intent into
                    # two groups downstream.
                    intent = " ".join(
                        unicodedata.normalize("NFC", value).split()
                    ).casefold()
        if len(stated_intents) > 1:
            raise ValueError(f"Line {line_number}: intent fields disagree")
        cases.append(EvalCase(case_id.strip(), prompt.strip(), [item.strip() for item in expected], intent))
        if len(cases) > MAX_DATASET_CASES:
            raise ValueError(f"Dataset exceeds the {MAX_DATASET_CASES}-case limit")
    if not cases:
        raise ValueError("Dataset has no evaluation cases")
    return cases


def _tokens(text: str) -> set[str]:
    # Unicode word characters, not only a-z0-9: a prompt
    # written in a non-Latin script must contribute its
    # words, or two different prompts tokenize alike and
    # dedupe as near-duplicates nobody wrote.
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def case_fingerprint(case: EvalCase) -> str:
    """Return a stable fingerprint for exact duplicate detection."""
    # The fingerprint is public API, so a direct caller
    # gets the dedupe verdicts here too: a non-record
    # leaks an AttributeError off its fields, a
    # non-string prompt or phrase leaks a TypeError
    # from the normaliser, and a bare-string
    # expected_contains fingerprints its characters as
    # phrases. Fail as the caller error it is, as the
    # dedupe rejects the same case before
    # fingerprinting it.
    if not isinstance(case, EvalCase):
        raise ValueError("cases must be eval case records")
    if not isinstance(case.prompt, str) or not case.prompt.strip():
        raise ValueError("case prompt must be a non-empty string")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in case.prompt):
        # The loader refuses a lone-surrogate prompt
        # because no UTF-8 write can encode it: a
        # direct caller gets the same verdict here
        # instead of a fingerprint for a case the
        # split then fails to write back, as the
        # endpoint prompt already fails by name.
        raise ValueError("case prompt must not contain lone surrogates")
    if not isinstance(case.intent, str) or not case.intent.strip():
        raise ValueError("case intent must be a non-empty string")
    if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in case.intent):
        # The loader rejects an intent carrying an
        # invisible character because it splits one
        # intent into two indistinguishable groups:
        # a direct caller gets the same verdict
        # instead of a fingerprint for a group
        # nobody can name.
        raise ValueError("case intent must not contain invisible characters")
    if any(_is_blank_rendering(char) for char in case.intent):
        # The loader rejects an intent carrying a
        # blank-rendering character because it shows
        # as nothing in listings yet splits one intent
        # into two indistinguishable groups the same
        # way: a direct caller gets the same verdict.
        raise ValueError("case intent must not contain blank-rendering characters")
    if _contains_unassigned_or_private_use(case.intent):
        raise ValueError(
            "case intent must not contain unassigned or private-use characters"
        )
    if _contains_orphan_mark(case.intent):
        raise ValueError(
            "case intent must not contain orphan combining marks"
        )
    if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in case.intent):
        # The loader rejects a Cyrillic lookalike
        # in an intent because it splits one intent
        # into two indistinguishable groups: a
        # direct caller gets the same verdict.
        raise ValueError("case intent must not contain Cyrillic lookalike impersonator characters")
    if any(char in _GREEK_LOOKALIKE_LETTERS for char in case.intent):
        # The loader rejects a Greek lookalike in
        # an intent for the same reason: a direct
        # caller gets the same verdict.
        raise ValueError("case intent must not contain Greek lookalike impersonator characters")
    if _contains_fullwidth(case.intent):
        # The loader rejects a fullwidth letter or
        # digit in an intent for the same reason:
        # a direct caller gets the same verdict.
        raise ValueError("case intent must not contain fullwidth impersonator characters")
    family = _compatibility_impostor_family(case.intent)
    if family is not None:
        # The loader rejects a compatibility-folding
        # form in an intent for the same reason: a
        # direct caller gets the same verdict.
        raise ValueError(f"case intent must not contain {family} impersonator characters")
    family = _lookalike_letter_family(case.intent)
    if family is not None:
        # A lookalike letter reads as the plain
        # Latin letter it resembles in listings yet
        # compares as a different identity, so it
        # impersonates the plain spelling the same
        # way a compatibility-folding form does.
        raise ValueError(
            f"case intent must not contain {family} impersonator characters"
        )
    if _contains_dot_impostor(case.intent):
        # The loader rejects a dot-shaped character
        # in an intent because it splits one intent
        # into two indistinguishable groups: a direct
        # caller gets the same verdict.
        raise ValueError("case intent must not contain dot impersonator characters")
    if _contains_slash_impostor(case.intent):
        # The loader rejects a slash-shaped character
        # in an intent for the same reason: a direct
        # caller gets the same verdict.
        raise ValueError("case intent must not contain slash impersonator characters")
    if _contains_dash_impostor(case.intent):
        # The loader rejects a dash-shaped character
        # in an intent for the same reason: a direct
        # caller gets the same verdict.
        raise ValueError("case intent must not contain dash impersonator characters")
    if _contains_underscore_impostor(case.intent):
        # A non-ASCII underscore reads as the
        # separator underscore in listings yet
        # compares as a different identity, so it
        # impersonates the underscored spelling
        # the same way a dash impostor does.
        raise ValueError("case intent must not contain underscore impersonator characters")
    if _contains_quote_impostor(case.intent):
        # A typographic quote reads as the quote
        # character in listings yet compares as a
        # different identity, so it impersonates
        # the quoted spelling the same way an
        # underscore impostor does.
        raise ValueError("case intent must not contain quote impersonator characters")
    if _contains_asterisk_impostor(case.intent):
        # An asterisk-shaped symbol reads as the glob
        # wildcard in listings yet compares as a
        # different identity, so it impersonates the
        # wildcard spelling the same way a quote
        # impostor does.
        raise ValueError("case intent must not contain asterisk impersonator characters")
    if _contains_parenthesis_impostor(case.intent):
        # A parenthesis-shaped ornament reads as the grouping
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # grouped spelling the same way an asterisk
        # impostor does.
        raise ValueError("case intent must not contain parenthesis impersonator characters")
    if _contains_bracket_impostor(case.intent):
        # A bracket-shaped ornament reads as the grouping
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # grouped spelling the same way a parenthesis
        # impostor does.
        raise ValueError("case intent must not contain bracket impersonator characters")
    if _contains_brace_impostor(case.intent):
        # A brace-shaped ornament reads as the expansion
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # expanded spelling the same way a bracket
        # impostor does.
        raise ValueError("case intent must not contain brace impersonator characters")
    if _contains_angle_impostor(case.intent):
        # An angle-shaped ornament reads as the redirection
        # bracket in listings yet compares as a
        # different identity, so it impersonates the
        # redirected spelling the same way a brace
        # impostor does.
        raise ValueError("case intent must not contain angle impersonator characters")
    if _contains_colon_impostor(case.intent):
        # A colon-shaped character reads as the port separator in
        # listings yet compares as a different identity, so it
        # impersonates the colon spelling the same way an angle impostor
        # does.
        raise ValueError("case intent must not contain colon impersonator characters")
    if _contains_semicolon_impostor(case.intent):
        # A semicolon-shaped character reads as the parameter
        # separator in listings yet compares as a different identity,
        # so it impersonates the semicolon spelling the same way a
        # colon impostor does.
        raise ValueError("case intent must not contain semicolon impersonator characters")
    if _contains_comma_impostor(case.intent):
        # A comma-shaped character reads as the list separator in
        # listings yet compares as a different identity, so it
        # impersonates the comma spelling the same way an angle impostor
        # does.
        raise ValueError("case intent must not contain comma impersonator characters")
    if _contains_pipe_impostor(case.intent):
        # A pipe-shaped character reads as the shell pipe separator in
        # listings yet compares as a different identity, so it
        # impersonates the piped spelling the same way an angle impostor
        # does.
        raise ValueError("case intent must not contain pipe impersonator characters")
    if _contains_tilde_impostor(case.intent):
        # A tilde-shaped character reads as the home directory marker in
        # listings yet compares as a different identity, so it
        # impersonates the tilded spelling the same way a pipe impostor
        # does.
        raise ValueError("case intent must not contain tilde impersonator characters")
    if _contains_caret_impostor(case.intent):
        # A caret-shaped character reads as the pattern anchor in
        # listings yet compares as a different identity, so it
        # impersonates the anchored spelling the same way a tilde
        # impostor does.
        raise ValueError("case intent must not contain caret impersonator characters")
    if _contains_hash_impostor(case.intent):
        # A hash-shaped character reads as the fragment marker in
        # listings yet compares as a different identity, so it
        # impersonates the hashed spelling the same way a caret impostor
        # does.
        raise ValueError("case intent must not contain hash impersonator characters")
    if _contains_ampersand_impostor(case.intent):
        # An ampersand-shaped character reads as the query separator in
        # listings yet compares as a different identity, so it
        # impersonates the joined spelling the same way a hash impostor
        # does.
        raise ValueError("case intent must not contain ampersand impersonator characters")
    if _contains_question_impostor(case.intent):
        # A question-shaped character reads as the query marker in
        # listings yet compares as a different identity, so it
        # impersonates the questioned spelling the same way an ampersand
        # impostor does.
        raise ValueError("case intent must not contain question impersonator characters")
    if _contains_exclamation_impostor(case.intent):
        # An exclamation-shaped character reads as the history expansion
        # mark in listings yet compares as a different identity, so it
        # impersonates the exclaimed spelling the same way a question
        # impostor does.
        raise ValueError("case intent must not contain exclamation impersonator characters")
    if _contains_plus_impostor(case.intent):
        # A plus-shaped character reads as the joining mark in listings
        # yet compares as a different identity, so it impersonates the
        # joined spelling the same way an exclamation impostor does.
        raise ValueError("case intent must not contain plus impersonator characters")
    if _contains_cross_impostor(case.intent):
        # A cross-shaped character reads as the letter x joining mark in
        # listings yet compares as a different identity, so it
        # impersonates the crossed spelling the same way a plus impostor
        # does.
        raise ValueError("case intent must not contain cross impersonator characters")
    if _contains_division_impostor(case.intent):
        # A division-shaped character reads as the slash separator in
        # listings yet compares as a different identity, so it
        # impersonates the divided spelling the same way a cross
        # impostor does.
        raise ValueError("case intent must not contain division impersonator characters")
    if _contains_grave_impostor(case.intent):
        # A grave-shaped character reads as the shell substitution
        # backtick in listings yet compares as a different identity, so
        # it impersonates the quoted spelling the same way a division
        # impostor does.
        raise ValueError("case intent must not contain grave impersonator characters")
    if _contains_dollar_impostor(case.intent):
        # A dollar-shaped character reads as the currency marker in
        # listings yet compares as a different identity, so it
        # impersonates the dollar spelling the same way a grave impostor
        # does.
        raise ValueError("case intent must not contain dollar impersonator characters")
    if _contains_percent_impostor(case.intent):
        # A percent-shaped character reads as the format marker in
        # listings yet compares as a different identity, so it
        # impersonates the percent spelling the same way a dollar
        # impostor does.
        raise ValueError("case intent must not contain percent impersonator characters")
    if _contains_equals_impostor(case.intent):
        # An equals-shaped character reads as the assignment separator in
        # listings yet compares as a different identity, so it
        # impersonates the assigned spelling the same way a percent
        # impostor does.
        raise ValueError("case intent must not contain equals impersonator characters")
    if _contains_at_impostor(case.intent):
        # An at-sign-shaped character reads as the mention marker in
        # listings yet compares as a different identity, so it
        # impersonates the mentioned spelling the same way an equals
        # impostor does.
        raise ValueError("case intent must not contain at-sign impersonator characters")
    if _contains_backslash_impostor(case.intent):
        # A backslash-shaped character reads as the path separator in
        # listings yet compares as a different identity, so it
        # impersonates the pathed spelling the same way an at-sign
        # impostor does.
        raise ValueError("case intent must not contain backslash impersonator characters")
    if any(char.isspace() and char != " " for char in case.intent):
        # The loader rejects a non-plain-space
        # whitespace character in an intent for the
        # same reason: a direct caller gets the same
        # verdict. Plain spaces stay valid: multi-word
        # intents use them.
        raise ValueError("case intent must not contain whitespace impersonator characters")
    if _contains_decomposed(case.intent):
        # The loader rejects a decomposed spelling in
        # an intent for the same reason: a direct
        # caller gets the same verdict.
        raise ValueError("case intent must not contain decomposed impersonator characters")
    if (
        not isinstance(case.expected_contains, list)
        or not case.expected_contains
        or any(
            not isinstance(item, str) or not item.strip()
            for item in case.expected_contains
        )
    ):
        raise ValueError(
            "case expected phrases must be a non-empty list of non-empty strings"
        )
    if any(
        0xD800 <= ord(char) <= 0xDFFF
        for item in case.expected_contains
        for char in item
    ):
        # The loader and scoring refuse a lone-
        # surrogate phrase because it can never match
        # a real output and no report write can encode
        # it: a direct caller gets the same verdict
        # instead of a fingerprint for such a case.
        raise ValueError(
            "case expected phrases must not contain lone surrogates"
        )
    folded_expected = [
        " ".join(unicodedata.normalize("NFC", item).split()).casefold()
        for item in case.expected_contains
    ]
    if len(set(folded_expected)) != len(folded_expected):
        # The loader rejects phrases that differ only
        # by case or spacing as one expectation stated
        # twice: a direct caller gets the same verdict
        # instead of a fingerprint that silently drops
        # the repeated phrase.
        raise ValueError("case expected phrases must not contain duplicate phrases")
    payload = {
        # Fold internal whitespace as the loader does, so
        # "web  search" and "web search" state one intent
        # and fingerprint alike.
        "intent": " ".join(unicodedata.normalize("NFC", case.intent).split()).casefold(),
        # Keep token order: word order carries meaning, so
        # "dog bites man" and "man bites dog" are not duplicates.
        # A prompt with no word tokens at all ("???") would
        # tokenize to the empty string and fingerprint like
        # every other tokenless prompt, so fall back to the
        # folded raw prompt: "???" and "!!!" are different
        # cases, not exact duplicates.
        "prompt": " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", case.prompt).casefold()))
        or " ".join(unicodedata.normalize("NFC", case.prompt).split()).casefold(),
        # Fold internal whitespace runs in expected
        # phrases as the loader does, so fingerprints
        # agree on what counts as the same expectation.
        "expected": sorted({" ".join(unicodedata.normalize("NFC", item).split()).casefold() for item in case.expected_contains}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _exact_threshold(value: int | float | Decimal | Fraction) -> Fraction:
    # Decide near-duplicate verdicts on the exact
    # stored threshold, as the gates decide on exact
    # scores: converting to float first can move a
    # threshold across a similarity it exactly misses
    # (a Fraction just above 1/3 and the float nearest
    # 1/3 share one float, yet the fraction is above
    # a 1/3 similarity).
    if isinstance(value, float):
        # A float threshold states a decimal quantity,
        # so its exact value is the decimal it spells,
        # as in the accuracy gates.
        return Fraction(Decimal(str(value)))
    if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
        # Fraction(Decimal) materializes 10**exponent:
        # an exponent this far out names a value below
        # float resolution, so its float conversion
        # already decides it, as in the experiment gate.
        return Fraction(float(value))
    return Fraction(value)


def _case_tokens(case: EvalCase) -> set[str]:
    # Tokenize expected phrases into words as well, so a multi-word
    # expectation contributes its terms instead of one unmatched
    # whole-phrase token.
    tokens = _tokens(case.prompt)
    for item in case.expected_contains:
        tokens |= _tokens(item)
    return tokens


def dedupe_cases(cases: list[EvalCase], near_threshold: float = 0.9) -> tuple[list[EvalCase], dict[str, Any]]:
    """Remove exact and near-duplicate cases so accuracy stays honest."""
    # A Decimal or Fraction threshold is a stored
    # number, as the gates accept: judge its range on
    # the stored value, since float() on a huge int
    # threshold raises OverflowError instead of the
    # range verdict.
    if isinstance(near_threshold, bool) or not isinstance(near_threshold, (int, float, Decimal, Fraction)):
        raise ValueError("near_threshold must be between 0 and 1")
    if isinstance(near_threshold, Decimal) and not near_threshold.is_finite():
        raise ValueError("near_threshold must be between 0 and 1")
    if not 0 <= near_threshold <= 1:
        raise ValueError("near_threshold must be between 0 and 1")
    if not isinstance(cases, (list, tuple)):
        # A bare string or mapping is not a list of
        # cases: iterating it would fingerprint its
        # characters or keys instead of naming the
        # caller error, as with a bare mistakes list.
        raise ValueError("cases must be a list of eval cases")
    exact_threshold = _exact_threshold(near_threshold)
    kept: list[EvalCase] = []
    kept_tokens: list[set[str]] = []
    kept_intents: list[str] = []
    fingerprints: dict[str, str] = {}
    duplicates: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    for case in cases:
        # A direct caller bypassing the loader gets the
        # loader's verdicts: a blank id or prompt, or
        # expected phrases that are not a non-empty list
        # of non-empty strings, is malformed input, not a
        # case to fingerprint and report under an empty
        # name.
        if not isinstance(case, EvalCase):
            raise ValueError("cases must be eval case records")
        if not isinstance(case.case_id, str) or not case.case_id.strip():
            raise ValueError("case id must be a non-empty string")
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in case.case_id):
            # The loader rejects an id carrying an
            # invisible character because it can
            # impersonate a clean id in every listing:
            # a direct caller bypassing the loader gets
            # the same verdict instead of a dedup report
            # naming cases nobody can tell apart.
            raise ValueError(
                "case id must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in case.case_id):
            # The loader rejects an id carrying a
            # blank-rendering character because it shows
            # as nothing in listings yet can impersonate
            # a clean id the same way: a direct caller
            # bypassing the loader gets the same verdict.
            raise ValueError(
                "case id must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(case.case_id):
            raise ValueError(
                "case id must not contain unassigned or private-use characters"
            )
        if _contains_orphan_mark(case.case_id):
            raise ValueError(
                "case id must not contain orphan combining marks"
            )
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in case.case_id):
            # The loader rejects a Cyrillic lookalike
            # in an id because it can impersonate a
            # clean id in every listing: a direct
            # caller bypassing the loader gets the
            # same verdict.
            raise ValueError(
                "case id must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in case.case_id):
            # The loader rejects a Greek lookalike in
            # an id for the same reason: a direct
            # caller bypassing the loader gets the
            # same verdict.
            raise ValueError(
                "case id must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(case.case_id):
            # The loader rejects a fullwidth letter
            # or digit in an id for the same reason:
            # a direct caller bypassing the loader
            # gets the same verdict instead of a
            # dedup report naming cases nobody can
            # tell apart.
            raise ValueError(
                "case id must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(case.case_id)
        if family is not None:
            # The loader rejects a compatibility-
            # folding form in an id for the same
            # reason: a direct caller bypassing the
            # loader gets the same verdict instead
            # of a dedup report naming cases nobody
            # can tell apart.
            raise ValueError(
                f"case id must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(case.case_id)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"case id must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(case.case_id):
            # The loader rejects a dot-shaped character
            # in an id because it can impersonate a
            # clean id in every listing: a direct caller
            # bypassing the loader gets the same verdict.
            raise ValueError(
                "case id must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(case.case_id):
            # The loader rejects a slash-shaped character
            # in an id for the same reason: a direct caller
            # bypassing the loader gets the same verdict.
            raise ValueError(
                "case id must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(case.case_id):
            # The loader rejects a dash-shaped character
            # in an id for the same reason: a direct caller
            # bypassing the loader gets the same verdict.
            raise ValueError(
                "case id must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(case.case_id):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "case id must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(case.case_id):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "case id must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(case.case_id):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "case id must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(case.case_id):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "case id must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(case.case_id):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "case id must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(case.case_id):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "case id must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(case.case_id):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "case id must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(case.case_id):
            # A colon-shaped character reads as the port separator in
            # listings yet compares as a different identity, so it
            # impersonates the colon spelling the same way an angle impostor
            # does.
            raise ValueError(
                "case id must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(case.case_id):
            # A semicolon-shaped character reads as the parameter
            # separator in listings yet compares as a different identity,
            # so it impersonates the semicolon spelling the same way a
            # colon impostor does.
            raise ValueError(
                "case id must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(case.case_id):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way an angle impostor
            # does.
            raise ValueError(
                "case id must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(case.case_id):
            # A pipe-shaped character reads as the shell pipe separator
            # in listings yet compares as a different identity, so it
            # impersonates the piped spelling the same way an angle
            # impostor does.
            raise ValueError(
                "case id must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(case.case_id):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a pipe
            # impostor does.
            raise ValueError(
                "case id must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(case.case_id):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "case id must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(case.case_id):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "case id must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(case.case_id):
            # An ampersand-shaped character reads as the query separator
            # in listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way a hash
            # impostor does.
            raise ValueError(
                "case id must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(case.case_id):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "case id must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(case.case_id):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "case id must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(case.case_id):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "case id must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(case.case_id):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity, so
            # it impersonates the crossed spelling the same way a plus
            # impostor does.
            raise ValueError(
                "case id must not contain cross impersonator characters"
            )
        if _contains_division_impostor(case.case_id):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "case id must not contain division impersonator characters"
            )
        if _contains_grave_impostor(case.case_id):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different identity,
            # so it impersonates the quoted spelling the same way a
            # division impostor does.
            raise ValueError(
                "case id must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(case.case_id):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                "case id must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(case.case_id):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                "case id must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(case.case_id):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                "case id must not contain equals impersonator characters"
            )
        if _contains_at_impostor(case.case_id):
            # An at-sign-shaped character reads as the mention marker in
            # listings yet compares as a different identity, so it
            # impersonates the mentioned spelling the same way an equals
            # impostor does.
            raise ValueError(
                "case id must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(case.case_id):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                "case id must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in case.case_id):
            # The loader rejects a non-plain-space
            # whitespace character in an id for the same
            # reason: a direct caller bypassing the loader
            # gets the same verdict. Plain spaces stay
            # valid: multi-word ids use them.
            raise ValueError(
                "case id must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(case.case_id):
            # The loader rejects a decomposed spelling in
            # an id for the same reason: a direct caller
            # bypassing the loader gets the same verdict.
            raise ValueError(
                "case id must not contain decomposed impersonator characters"
            )
        if not isinstance(case.prompt, str) or not case.prompt.strip():
            raise ValueError(f"Case {case.case_id} prompt must be a non-empty string")
        if (
            not isinstance(case.expected_contains, list)
            or not case.expected_contains
            or any(
                not isinstance(item, str) or not item.strip()
                for item in case.expected_contains
            )
        ):
            raise ValueError(
                f"Case {case.case_id} expected phrases must be a "
                "non-empty list of non-empty strings"
            )
        folded_expected = [
            " ".join(unicodedata.normalize("NFC", item).split()).casefold()
            for item in case.expected_contains
        ]
        if len(set(folded_expected)) != len(folded_expected):
            raise ValueError(
                f"Case {case.case_id} expected phrases must not contain duplicate phrases"
            )
        if not isinstance(case.intent, str) or not case.intent.strip():
            raise ValueError(f"Case {case.case_id} intent must be a non-empty string")
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain unassigned or private-use characters"
            )
        if _contains_orphan_mark(case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain orphan combining marks"
            )
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(case.intent):
            raise ValueError(
                f"Case {case.case_id} intent must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(case.intent)
        if family is not None:
            raise ValueError(
                f"Case {case.case_id} intent must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(case.intent)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(case.intent):
            # The loader rejects a dot-shaped character
            # in an intent for the same reason: a direct
            # caller bypassing the loader gets the same
            # verdict.
            raise ValueError(
                f"Case {case.case_id} intent must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(case.intent):
            # The loader rejects a slash-shaped character
            # in an intent for the same reason: a direct
            # caller bypassing the loader gets the same
            # verdict.
            raise ValueError(
                f"Case {case.case_id} intent must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(case.intent):
            # The loader rejects a dash-shaped character
            # in an intent for the same reason: a direct
            # caller bypassing the loader gets the same
            # verdict.
            raise ValueError(
                f"Case {case.case_id} intent must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(case.intent):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(case.intent):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(case.intent):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(case.intent):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(case.intent):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(case.intent):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(case.intent):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(case.intent):
            # A colon-shaped character reads as the port separator in
            # listings yet compares as a different identity, so it
            # impersonates the colon spelling the same way an angle impostor
            # does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(case.intent):
            # A semicolon-shaped character reads as the parameter
            # separator in listings yet compares as a different identity,
            # so it impersonates the semicolon spelling the same way a
            # colon impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(case.intent):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way an angle impostor
            # does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(case.intent):
            # A pipe-shaped character reads as the shell pipe separator
            # in listings yet compares as a different identity, so it
            # impersonates the piped spelling the same way an angle
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(case.intent):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a pipe
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(case.intent):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(case.intent):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(case.intent):
            # An ampersand-shaped character reads as the query separator
            # in listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way a hash
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(case.intent):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(case.intent):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(case.intent):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(case.intent):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity, so
            # it impersonates the crossed spelling the same way a plus
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain cross impersonator characters"
            )
        if _contains_division_impostor(case.intent):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain division impersonator characters"
            )
        if _contains_grave_impostor(case.intent):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different identity,
            # so it impersonates the quoted spelling the same way a
            # division impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(case.intent):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(case.intent):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(case.intent):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain equals impersonator characters"
            )
        if _contains_at_impostor(case.intent):
            # An at-sign-shaped character reads as the mention marker in
            # listings yet compares as a different identity, so it
            # impersonates the mentioned spelling the same way an equals
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(case.intent):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                f"Case {case.case_id} intent must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in case.intent):
            # The loader rejects a non-plain-space
            # whitespace character in an intent for the
            # same reason: a direct caller bypassing the
            # loader gets the same verdict. Plain spaces
            # stay valid: multi-word intents use them.
            raise ValueError(
                f"Case {case.case_id} intent must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(case.intent):
            # The loader rejects a decomposed spelling
            # in an intent for the same reason: a direct
            # caller bypassing the loader gets the same
            # verdict.
            raise ValueError(
                f"Case {case.case_id} intent must not contain decomposed impersonator characters"
            )
        fingerprint = case_fingerprint(case)
        # Case ids name one case, as the loader enforces:
        # a reused id on different content would make
        # duplicate_of reporting name two cases at once,
        # so a direct caller bypassing the loader fails
        # loudly instead of corrupting the dedup report.
        folded_id = " ".join(unicodedata.normalize("NFC", case.case_id).split()).casefold()
        if folded_id in seen_ids and seen_ids[folded_id] != fingerprint:
            raise ValueError(f"duplicate case id {case.case_id!r}")
        seen_ids.setdefault(folded_id, fingerprint)
        if fingerprint in fingerprints:
            duplicates.append({"id": case.case_id, "duplicate_of": fingerprints[fingerprint], "kind": "exact"})
            continue
        case_tokens = _case_tokens(case)
        # Same intent folding as the fingerprint: a
        # whitespace variant of one intent must not let
        # a near-duplicate slip past the intent gate.
        # Fold the candidate once and reuse each kept
        # case's folded intent from when it was kept,
        # instead of refolding both sides of every pair.
        folded_intent = " ".join(
            unicodedata.normalize("NFC", case.intent).split()
        ).casefold()
        near_of = None
        near_score: Fraction | None = None
        for existing, existing_tokens, existing_intent in zip(
            kept, kept_tokens, kept_intents
        ):
            if existing_intent != folded_intent:
                continue
            if not case_tokens or not existing_tokens:
                # A tokenless case carries no token
                # evidence for a near-duplicate verdict:
                # its zero similarity is the absence of a
                # comparison, not a measured overlap, so
                # even a zero threshold must not merge
                # distinct tokenless prompts, as in the
                # mistake dedupe.
                continue
            score = Fraction(
                len(case_tokens & existing_tokens),
                len(case_tokens | existing_tokens),
            )
            # A zero threshold is met by a measured zero
            # similarity: seeding the best score at zero
            # and requiring a strict improvement would
            # keep every zero-overlap case the threshold
            # says to dedupe, unlike the mistake dedupe.
            if score >= exact_threshold and (
                near_score is None or score > near_score
            ):
                near_of = existing.case_id
                near_score = score
        if near_of is not None:
            duplicates.append(
                {"id": case.case_id, "duplicate_of": near_of, "kind": "near", "similarity": round(float(near_score), 4)}
            )
            continue
        fingerprints[fingerprint] = case.case_id
        kept.append(case)
        kept_tokens.append(case_tokens)
        kept_intents.append(folded_intent)
    return kept, {
        "input": len(cases),
        "kept": len(kept),
        "removed": len(duplicates),
        "duplicates": duplicates,
    }


def score_output(output: str, expected_contains: list[str]) -> dict[str, Any]:
    if not isinstance(output, str):
        raise ValueError("Model output must be a string")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in output):
        # A lone-surrogate output is echoed into the
        # evaluate, dialogue and regression reports, so
        # it scored as a real answer and then crashed
        # the first UTF-8 report write with a raw codec
        # error, as a lone-surrogate phrase already
        # fails below and a local prediction already
        # fails in the local responder. Naming it here
        # records it as the responder failure it is.
        raise ValueError("Model output must not contain lone surrogates")
    if not isinstance(expected_contains, list) or not expected_contains or any(not isinstance(item, str) or not item.strip() for item in expected_contains):
        raise ValueError("Expected phrases must be a non-empty list of non-empty strings")
    for item in expected_contains:
        if any(0xD800 <= ord(char) <= 0xDFFF for char in item):
            # A lone-surrogate phrase can never match a
            # real output and lands in the matched/missing
            # lists no report write can encode, so it
            # fails here as the endpoint prompt does.
            raise ValueError(
                "Expected phrases must not contain lone surrogates"
            )
        if not any(
            not char.isspace()
            and unicodedata.category(char)
            not in ("Cc", "Cf", "Cs", "Zl", "Zp")
            and not _is_blank_rendering(char)
            for char in item
        ):
            # Whitespace is not the only blank spelling:
            # an invisible-only or blank-rendering-only
            # phrase passed strip() and scored a perfect
            # 1.0 against an equally blank output,
            # measuring nothing, as an invisible-only
            # prompt already fails at the endpoint.
            # Invisible characters beside visible text
            # stay: joiners carry real spelling.
            raise ValueError("Expected phrases must contain visible text")
    # Fold case and every whitespace run: the loader and
    # the fingerprint already treat "new  york" and
    # "new york" as one expectation, so scoring must too,
    # or a phrase the dataset accepts can never match an
    # output that spaces it normally.
    normalized = " ".join(unicodedata.normalize("NFC", output).split()).casefold()
    # Phrases that differ only in case or padding state one
    # expectation, so score over the distinct folded phrases:
    # listing "ip address" twice must not count it twice.
    unique: list[str] = []
    seen_folded: set[str] = set()
    for item in expected_contains:
        folded = " ".join(unicodedata.normalize("NFC", item).split()).casefold()
        if folded not in seen_folded:
            seen_folded.add(folded)
            unique.append(item)
    # Match on the folded phrase: padding around an
    # expectation is not part of the phrase, so
    # " ip address " must match the same output as
    # "ip address" instead of never matching.
    matched = [
        item for item in unique if " ".join(unicodedata.normalize("NFC", item).split()).casefold() in normalized
    ]
    matched_folded = {" ".join(unicodedata.normalize("NFC", item).split()).casefold() for item in matched}
    score = len(matched) / len(unique)
    return {
        "score": round(score, 4),
        "matched": matched,
        "missing": [
            item
            for item in unique
            if " ".join(unicodedata.normalize("NFC", item).split()).casefold() not in matched_folded
        ],
    }


def _validate_annotation_inner_fields(
    annotations: Any, where: str, label: str = "annotation"
) -> None:
    # Annotation objects whose inner fields are malformed
    # carry citations that cannot be read: a non-text type,
    # a citation carrier that is not a non-empty object, or
    # citation text/index fields of the wrong shape name a
    # broken citation state, as a malformed annotations
    # list itself does. Valid, null and omitted inner
    # fields stay accepted, as compatible runtimes may
    # send any of those shapes.
    if not isinstance(annotations, list):
        return
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        carriers = [annotation]
        for carrier_field in ("url_citation", "file_citation", "file_path"):
            carrier = annotation.get(carrier_field)
            if carrier is None:
                continue
            if not isinstance(carrier, dict) or not carrier:
                raise TypeError(f"{where} {label} {carrier_field} is not an object")
            carriers.append(carrier)
        for carrier in carriers:
            for text_field in ("type", "url", "file_id"):
                value = carrier.get(text_field)
                if value is not None and (
                    not isinstance(value, str) or not value.strip()
                ):
                    raise TypeError(f"{where} {label} {text_field} is not text")
                if isinstance(value, str) and (
                    _contains_unassigned_or_private_use(value)
                ):
                    # A citation identity carrying an
                    # unassigned or private-use character
                    # is non-blank text yet shows as a box
                    # or blank in listings, so the cited
                    # source cannot be read or matched, as
                    # response and message identities
                    # already refuse it by name.
                    raise TypeError(
                        f"{where} {label} {text_field} must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(value, str) and _contains_orphan_mark(value):
                    # An orphan combining mark in the
                    # citation identity renders on a
                    # dotted placeholder or vanishes in
                    # listings yet names a different
                    # source the same way. A mark riding
                    # on a letter stays valid.
                    raise TypeError(
                        f"{where} {label} {text_field} must not contain "
                        "orphan combining marks"
                    )
            for text_field in ("title", "filename"):
                value = carrier.get(text_field)
                if value is not None and not isinstance(value, str):
                    raise TypeError(f"{where} {label} {text_field} is not text")
                if text_field == "filename" and isinstance(
                    value, str
                ) and _contains_unassigned_or_private_use(value):
                    # A filename names the cited file, so
                    # it is an identity, not free text like
                    # the title beside it: an unassigned
                    # or private-use character shows as a
                    # box or blank in listings, so the
                    # file cannot be read or matched, as
                    # citation identities already refuse
                    # it by name. The title stays
                    # untouched.
                    raise TypeError(
                        f"{where} {label} filename must not contain "
                        "unassigned or private-use characters"
                    )
                if text_field == "filename" and isinstance(
                    value, str
                ) and _contains_orphan_mark(value):
                    # An orphan combining mark in the
                    # filename renders on a dotted
                    # placeholder or vanishes in listings
                    # yet names a different file the same
                    # way. A mark riding on a letter stays
                    # valid.
                    raise TypeError(
                        f"{where} {label} filename must not contain "
                        "orphan combining marks"
                    )
            for index_field in ("start_index", "end_index", "index"):
                value = carrier.get(index_field)
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise TypeError(f"{where} {label} {index_field} is not an index")


def _validate_source_entries(entries: Any, field: str, label: str) -> None:
    # Top-level search results, sources, references,
    # retrieval results, annotations, documents,
    # grounding, web search results, evidence, context,
    # retrieved documents, chunks, passages, retrieved
    # passages, source documents, supporting evidence,
    # retrieved context, retrieved chunks, supporting
    # documents, context chunks, source passages,
    # supporting passages, retrieved sources,
    # source chunks, context documents,
    # supporting chunks, retrieved evidence,
    # supporting sources, context passages,
    # source evidence, context evidence,
    # context sources, evidence chunks,
    # evidence sources, evidence passages,
    # evidence documents, evidence references,
    # context references, source references,
    # supporting references, retrieved references,
    # context citations, source citations,
    # evidence citations and retrieval references
    # that are not
    # a list of non-blank text or non-empty objects, or
    # whose inner link, snippet, score or rank fields
    # are malformed, cannot be read as the reply's
    # retrieved evidence, as malformed citations
    # cannot: ignoring them beside real text scores a
    # reply whose evidence state is broken as a clean
    # answer. A list of entry text or objects, an
    # empty list, and a null or omitted field stay
    # accepted, as compatible runtimes spell their
    # evidence either way, and unknown extra fields
    # stay accepted too.
    if entries is None:
        return
    if not isinstance(entries, list) or any(
        not (
            (isinstance(entry, str) and entry.strip())
            or (isinstance(entry, dict) and entry)
        )
        for entry in entries
    ):
        raise TypeError(f"response {field} are not a list")
    _validate_annotation_inner_fields(entries, "response", label=label)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        link = entry.get("link")
        if link is not None and (
            not isinstance(link, str) or not link.strip()
        ):
            raise TypeError(f"response {label} link is not text")
        if isinstance(link, str) and (
            _contains_unassigned_or_private_use(link)
        ):
            # A source link carrying an unassigned or
            # private-use character is non-blank text
            # yet shows as a box or blank in listings,
            # so the cited source cannot be read or
            # matched, as citation identities already
            # refuse it by name.
            raise TypeError(
                f"response {label} link must not contain "
                "unassigned or private-use characters"
            )
        if isinstance(link, str) and _contains_orphan_mark(link):
            # An orphan combining mark in the source
            # link renders on a dotted placeholder or
            # vanishes in listings yet names a
            # different source the same way. A mark
            # riding on a letter stays valid.
            raise TypeError(
                f"response {label} link must not contain "
                "orphan combining marks"
            )
        for text_field in ("snippet", "content"):
            value = entry.get(text_field)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"response {label} {text_field} is not text"
                )
        score = entry.get("score")
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score < 0
        ):
            raise TypeError(f"response {label} score is not a score")
        rank = entry.get("rank")
        if rank is not None and (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank < 0
        ):
            raise TypeError(f"response {label} rank is not a rank")


def _validate_search_entry_point(entry_point: Any) -> None:
    # A top-level search entry point may be spelled as
    # a list of entries, as the other search fields are,
    # or as the entry-point object grounding_metadata
    # carries, with rendered content: a non-empty object
    # whose rendered content, when present, is text. An
    # empty object, or an object whose rendered content
    # is not text, names a broken evidence state, as a
    # malformed list does: ignoring it beside real text
    # scores a reply whose evidence state cannot be read
    # as a clean answer. The list, empty-list, null and
    # omitted shapes stay accepted, as compatible
    # runtimes spell their entry point either way, and
    # unknown extra fields stay accepted too.
    if isinstance(entry_point, dict):
        if not entry_point:
            raise TypeError(
                "response search_entry_point is not an object"
            )
        rendered = entry_point.get("rendered_content")
        if rendered is not None and not isinstance(rendered, str):
            raise TypeError(
                "response search_entry_point rendered_content "
                "is not text"
            )
        return
    _validate_source_entries(
        entry_point, "search_entry_point", "search entry point"
    )


def _validate_grounding_metadata(metadata: Any) -> None:
    # Top-level grounding_metadata that is not an object,
    # or whose known inner lists (web search queries,
    # grounding chunks and grounding supports) or search
    # entry point are malformed, cannot be read as the
    # reply's grounding state, as malformed retrieved
    # documents cannot: ignoring it beside real text
    # scores a reply whose evidence state is broken as a
    # clean answer. A valid or empty object, empty or
    # null inner lists, and a null or omitted field stay
    # accepted, as compatible runtimes spell their
    # grounding either way, and unknown extra fields
    # stay accepted too.
    if metadata is None:
        return
    if not isinstance(metadata, dict):
        raise TypeError("response grounding_metadata is not an object")
    for field, label in (
        ("web_search_queries", "web search query"),
        ("grounding_chunks", "grounding chunk"),
        ("grounding_supports", "grounding support"),
    ):
        _validate_source_entries(
            metadata.get(field), f"grounding_metadata {field}", label
        )
    for chunk in metadata.get("grounding_chunks") or []:
        if not isinstance(chunk, dict):
            continue
        for carrier_field in ("web", "retrieved_context"):
            carrier = chunk.get(carrier_field)
            if carrier is None:
                continue
            if not isinstance(carrier, dict) or not carrier:
                raise TypeError(
                    f"response grounding chunk {carrier_field} "
                    "is not an object"
                )
            for text_field in ("uri", "url"):
                value = carrier.get(text_field)
                if value is not None and (
                    not isinstance(value, str) or not value.strip()
                ):
                    raise TypeError(
                        f"response grounding chunk {carrier_field} "
                        f"{text_field} is not text"
                    )
                if isinstance(value, str) and (
                    _contains_unassigned_or_private_use(value)
                ):
                    # A grounding chunk uri or url
                    # carrying an unassigned or
                    # private-use character is non-blank
                    # text yet shows as a box or blank
                    # in listings, so the grounded
                    # source cannot be read or matched,
                    # as citation identities already
                    # refuse it by name.
                    raise TypeError(
                        f"response grounding chunk {carrier_field} "
                        f"{text_field} must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(value, str) and _contains_orphan_mark(
                    value
                ):
                    # An orphan combining mark in the
                    # grounding chunk uri or url renders
                    # on a dotted placeholder or vanishes
                    # in listings yet names a different
                    # source the same way. A mark riding
                    # on a letter stays valid.
                    raise TypeError(
                        f"response grounding chunk {carrier_field} "
                        f"{text_field} must not contain "
                        "orphan combining marks"
                    )
            for text_field in ("title", "text"):
                value = carrier.get(text_field)
                if value is not None and not isinstance(value, str):
                    raise TypeError(
                        f"response grounding chunk {carrier_field} "
                        f"{text_field} is not text"
                    )
    for support in metadata.get("grounding_supports") or []:
        if not isinstance(support, dict):
            continue
        indices = support.get("grounding_chunk_indices")
        if indices is not None and (
            not isinstance(indices, list)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                for index in indices
            )
        ):
            raise TypeError(
                "response grounding support "
                "grounding_chunk_indices is not a list of indices"
            )
        scores = support.get("confidence_scores")
        if scores is not None and (
            not isinstance(scores, list)
            or any(
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or score < 0
                for score in scores
            )
        ):
            raise TypeError(
                "response grounding support "
                "confidence_scores is not a list of scores"
            )
    entry_point = metadata.get("search_entry_point")
    if entry_point is not None:
        if not isinstance(entry_point, dict):
            raise TypeError(
                "response grounding_metadata search_entry_point "
                "is not an object"
            )
        rendered = entry_point.get("rendered_content")
        if rendered is not None and not isinstance(rendered, str):
            raise TypeError(
                "response grounding_metadata search_entry_point "
                "rendered_content is not text"
            )


def _validate_media_part_inner_fields(part: dict[str, Any]) -> None:
    # Known media and file content parts whose carrier or
    # inner fields are malformed carry a modality that
    # cannot be read: a carrier that is not a non-empty
    # object, or an identity, payload or format field of
    # the wrong shape names a broken part state, as a
    # malformed audio or annotation field does. Unknown
    # named part types stay ignored beside text, and
    # valid, null and omitted inner fields stay accepted,
    # as compatible runtimes may send any of those shapes.
    carriers = {
        "image_url": (("url", "detail"), ()),
        "input_audio": (("data", "format"), ()),
        "file": (("file_id", "file_data"), ("filename",)),
    }
    spec = carriers.get(part.get("type"))
    if spec is None:
        return
    carrier = part.get(part["type"])
    if carrier is None:
        return
    if not isinstance(carrier, dict) or not carrier:
        raise TypeError(
            f"message content part {part['type']} is not an object"
        )
    nonblank_fields, text_fields = spec
    identity_fields = {
        "image_url": ("url", "detail"),
        "input_audio": ("format",),
        "file": ("file_id",),
    }[part["type"]]
    for text_field in nonblank_fields:
        value = carrier.get(text_field)
        if value is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise TypeError(
                f"message content part {part['type']} {text_field} is not text"
            )
        if text_field in identity_fields and isinstance(value, str) and (
            _contains_unassigned_or_private_use(value)
        ):
            # A media-part identity carrying an
            # unassigned or private-use character is
            # non-blank text yet shows as a box or
            # blank in listings, so the part cannot
            # be read or matched, as citation
            # identities already refuse it by name.
            # Payload fields stay untouched.
            raise TypeError(
                f"message content part {part['type']} {text_field} "
                "must not contain unassigned or private-use characters"
            )
        if text_field in identity_fields and isinstance(value, str) and (
            _contains_orphan_mark(value)
        ):
            # An orphan combining mark in the
            # media-part identity renders on a dotted
            # placeholder or vanishes in listings yet
            # names a different part the same way. A
            # mark riding on a letter stays valid.
            raise TypeError(
                f"message content part {part['type']} {text_field} "
                "must not contain orphan combining marks"
            )
    for text_field in text_fields:
        value = carrier.get(text_field)
        if value is not None and not isinstance(value, str):
            raise TypeError(
                f"message content part {part['type']} {text_field} is not text"
            )
        if text_field == "filename" and isinstance(value, str) and (
            _contains_unassigned_or_private_use(value)
        ):
            # A filename names the attached file, so it
            # is an identity, not a payload: an
            # unassigned or private-use character shows
            # as a box or blank in listings, so the
            # file cannot be read or matched, as
            # citation filenames already refuse it by
            # name. Payload fields stay untouched.
            raise TypeError(
                f"message content part {part['type']} filename "
                "must not contain unassigned or private-use characters"
            )
        if text_field == "filename" and isinstance(value, str) and (
            _contains_orphan_mark(value)
        ):
            # An orphan combining mark in the filename
            # renders on a dotted placeholder or
            # vanishes in listings yet names a
            # different file the same way. A mark
            # riding on a letter stays valid.
            raise TypeError(
                f"message content part {part['type']} filename "
                "must not contain orphan combining marks"
            )


def _validate_content_filter_results(results: Any, where: str) -> None:
    # Content filter results whose known category
    # objects or inner fields are malformed carry a
    # filtering state that cannot be read: a category
    # that is not an object, a filtered or detected
    # flag that is not a boolean, or a severity that
    # is not usable text names a broken safety state,
    # as a malformed finish reason does. Valid, empty,
    # null and omitted shapes and unknown extra fields
    # stay accepted, as compatible runtimes may send
    # any of those shapes or spell extra categories
    # their own way.
    if results is None:
        return
    if not isinstance(results, dict):
        raise TypeError(f"{where} content_filter_results is not an object")
    for category in (
        "hate",
        "self_harm",
        "sexual",
        "violence",
        "jailbreak",
        "protected_material_text",
        "protected_material_code",
        "custom_blocklists",
    ):
        entry = results.get(category)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise TypeError(
                f"{where} content_filter_results {category} is not an object"
            )
        for flag_field in ("filtered", "detected"):
            flag = entry.get(flag_field)
            if flag is not None and not isinstance(flag, bool):
                raise TypeError(
                    f"{where} content_filter_results {category} "
                    f"{flag_field} is not a boolean"
                )
        severity = entry.get("severity")
        if severity is not None and (
            not isinstance(severity, str) or not severity.strip()
        ):
            raise TypeError(
                f"{where} content_filter_results {category} "
                "severity is not text"
            )
        if isinstance(severity, str) and (
            _contains_unassigned_or_private_use(severity)
        ):
            # A severity carrying an unassigned or
            # private-use character is non-blank text
            # yet shows as a box or blank in listings,
            # so the filtering state cannot be read,
            # as terminal reasons already refuse it
            # by name.
            raise TypeError(
                f"{where} content_filter_results {category} "
                "severity must not contain unassigned or "
                "private-use characters"
            )
        if isinstance(severity, str) and _contains_orphan_mark(
            severity
        ):
            # An orphan combining mark in the severity
            # renders on a dotted placeholder or
            # vanishes in listings yet names a
            # different filtering state the same way.
            # A mark riding on a letter stays valid.
            raise TypeError(
                f"{where} content_filter_results {category} "
                "severity must not contain orphan "
                "combining marks"
            )
        citation = entry.get("citation")
        if citation is not None:
            if not isinstance(citation, dict):
                raise TypeError(
                    f"{where} content_filter_results {category} "
                    "citation is not an object"
                )
            for text_field in ("URL", "url", "license"):
                value = citation.get(text_field)
                if value is not None and (
                    not isinstance(value, str) or not value.strip()
                ):
                    raise TypeError(
                        f"{where} content_filter_results {category} "
                        f"citation {text_field} is not text"
                    )
                if isinstance(value, str) and (
                    _contains_unassigned_or_private_use(value)
                ):
                    # A citation identity carrying an
                    # unassigned or private-use
                    # character is non-blank text yet
                    # shows as a box or blank in
                    # listings, so the cited source
                    # cannot be read or matched, as
                    # citation identities elsewhere
                    # already refuse it by name.
                    raise TypeError(
                        f"{where} content_filter_results {category} "
                        f"citation {text_field} must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(value, str) and _contains_orphan_mark(
                    value
                ):
                    # An orphan combining mark in the
                    # citation identity renders on a
                    # dotted placeholder or vanishes in
                    # listings yet names a different
                    # source the same way. A mark
                    # riding on a letter stays valid.
                    raise TypeError(
                        f"{where} content_filter_results {category} "
                        f"citation {text_field} must not contain "
                        "orphan combining marks"
                    )
    error = results.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise TypeError(
                f"{where} content_filter_results error is not an object"
            )
        code = error.get("code")
        if code is not None and (
            isinstance(code, bool)
            or not isinstance(code, (str, int))
            or (isinstance(code, str) and not code.strip())
        ):
            raise TypeError(
                f"{where} content_filter_results error code is not text"
            )
        if isinstance(code, str) and (
            _contains_unassigned_or_private_use(code)
        ):
            # An error code carrying an unassigned or
            # private-use character is non-blank text
            # yet shows as a box or blank in listings,
            # so the filtering failure cannot be read
            # or matched, as severity identities
            # already refuse it by name. The free-text
            # message stays untouched.
            raise TypeError(
                f"{where} content_filter_results error code "
                "must not contain unassigned or "
                "private-use characters"
            )
        if isinstance(code, str) and _contains_orphan_mark(code):
            # An orphan combining mark in the error
            # code renders on a dotted placeholder or
            # vanishes in listings yet names a
            # different failure the same way. A mark
            # riding on a letter stays valid.
            raise TypeError(
                f"{where} content_filter_results error code "
                "must not contain orphan combining marks"
            )
        message = error.get("message")
        if message is not None and not isinstance(message, str):
            raise TypeError(
                f"{where} content_filter_results error message is not text"
            )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward model API credentials to redirected destinations."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAICompatibleClient:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: int = 60):
        # A non-string base_url or model is malformed
        # input, not a string to trim: fail as a
        # ValueError like every other client validation
        # instead of leaking a raw AttributeError or
        # TypeError from the string handling below.
        if base_url is not None and not isinstance(base_url, str):
            raise ValueError("base_url must be a string")
        if model is not None and not isinstance(model, str):
            raise ValueError("model must be a string")
        self.base_url = (base_url or os.getenv("GRAVION_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = (model or os.getenv("GRAVION_MODEL", "")).strip()
        self.api_key = api_key if api_key is not None else os.getenv("GRAVION_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        self.timeout = timeout

        # urlsplit silently strips tab/newline bytes, so
        # a base_url carrying whitespace or control
        # characters would parse as a different endpoint
        # than the one stated: reject it outright, as
        # the API key check below rejects the same bytes
        # in a header value. Format characters are
        # invisible in every listing too, so an endpoint
        # or model name carrying one impersonates the
        # clean spelling while naming a different host
        # or model: reject them as project and case
        # identities already do.
        if any(
            char.isspace()
            or ord(char) < 32
            or ord(char) == 127
            or unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for char in self.base_url
        ):
            raise ValueError(
                "base_url must not contain whitespace or control characters"
            )
        if any(
            char.isspace()
            or ord(char) < 32
            or ord(char) == 127
            or unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for char in self.model
        ):
            # Outer padding was trimmed above, so any
            # whitespace left names no single model
            # identifier an endpoint can resolve, as
            # with the endpoint and key checks.
            raise ValueError(
                "model must not contain whitespace or control characters"
            )
        if any(_is_blank_rendering(char) for char in self.model):
            # A blank-rendering character shows as
            # nothing in listings yet names a different
            # model at the endpoint, so it files results
            # under a model nobody can match to the
            # endpoint.
            raise ValueError(
                "model must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(self.model):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # names a different model at the endpoint,
            # so it files results under a model nobody
            # can match, as case identities already
            # refuse it by name.
            raise ValueError(
                "model must not contain unassigned or private-use characters"
            )
        if _contains_orphan_mark(self.model):
            # An orphan combining mark renders on a
            # dotted placeholder or vanishes in
            # listings yet names a different model the
            # same way. A mark riding on a letter
            # stays valid.
            raise ValueError(
                "model must not contain orphan combining marks"
            )
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in self.model):
            # A Cyrillic lookalike letter reads as the
            # Latin letter or digit it resembles in
            # listings yet names a different model at
            # the endpoint, so it files results under a
            # model nobody can match to the endpoint.
            raise ValueError(
                "model must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in self.model):
            # A Greek lookalike letter reads as the
            # Latin letter it resembles in listings yet
            # names a different model at the endpoint,
            # so it files results under a model nobody
            # can match the same way.
            raise ValueError(
                "model must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(self.model):
            # A fullwidth letter or digit reads as the
            # ASCII spelling in listings yet names a
            # different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a lookalike
            # letter does. The evaluate guard already
            # rejects the same name from a duck-typed
            # client; the endpoint client must reject
            # it too instead of sending it.
            raise ValueError(
                "model must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(self.model)
        if family is not None:
            # A compatibility-folding form reads as the
            # plain spelling in listings yet names a
            # different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a fullwidth
            # letter does.
            raise ValueError(
                f"model must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(self.model)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"model must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(self.model):
            # A dot-shaped character reads as the dot
            # separator in listings yet names a
            # different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a decomposed
            # spelling does. The endpoint path already
            # rejects the same character; the model
            # name must reject it too instead of
            # sending it.
            raise ValueError(
                "model must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(self.model):
            # A slash-shaped character reads as the
            # path separator in listings yet names a
            # different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a dot
            # impostor does. The endpoint path already
            # rejects the same character; the model
            # name must reject it too instead of
            # sending it.
            raise ValueError(
                "model must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(self.model):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet names
            # a different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a slash
            # impostor does. The plain hyphen-minus
            # stays valid: hyphenated model names use
            # it.
            raise ValueError(
                "model must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(self.model):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "model must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(self.model):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "model must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(self.model):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "model must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(self.model):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "model must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(self.model):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "model must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(self.model):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "model must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(self.model):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "model must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(self.model):
            # A colon-shaped character reads as the port separator in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as an angle impostor does.
            raise ValueError(
                "model must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(self.model):
            # A semicolon-shaped character reads as the parameter
            # separator in listings yet names a different model at the
            # endpoint, so it files results under a model nobody can
            # match to the endpoint, as a colon impostor does.
            raise ValueError(
                "model must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(self.model):
            # A comma-shaped character reads as the list separator in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as an angle impostor does.
            raise ValueError(
                "model must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(self.model):
            # A pipe-shaped character reads as the shell pipe separator
            # in listings yet names a different model at the endpoint,
            # so it files results under a model nobody can match to the
            # endpoint, as an angle impostor does.
            raise ValueError(
                "model must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(self.model):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet names a different model at the
            # endpoint, so it files results under a model nobody can
            # match to the endpoint, as a pipe impostor does.
            raise ValueError(
                "model must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(self.model):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet names a different model at the endpoint, so
            # it files results under a model nobody can match to the
            # endpoint, as a tilde impostor does.
            raise ValueError(
                "model must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(self.model):
            # A hash-shaped character reads as the fragment marker in
            # listings yet names a different model at the endpoint, so
            # it files results under a model nobody can match to the
            # endpoint, as a caret impostor does.
            raise ValueError(
                "model must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(self.model):
            # An ampersand-shaped character reads as the query separator
            # in listings yet names a different model at the endpoint,
            # so it files results under a model nobody can match to the
            # endpoint, as a hash impostor does.
            raise ValueError(
                "model must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(self.model):
            # A question-shaped character reads as the query marker in
            # listings yet names a different model at the endpoint, so
            # it files results under a model nobody can match to the
            # endpoint, as an ampersand impostor does.
            raise ValueError(
                "model must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(self.model):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet names a different model at
            # the endpoint, so it files results under a model nobody can
            # match to the endpoint, as a question impostor does.
            raise ValueError(
                "model must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(self.model):
            # A plus-shaped character reads as the joining mark in
            # listings yet names a different model at the endpoint, so
            # it files results under a model nobody can match to the
            # endpoint, as an exclamation impostor does.
            raise ValueError(
                "model must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(self.model):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet names a different model at the
            # endpoint, so it files results under a model nobody can
            # match to the endpoint, as a plus impostor does.
            raise ValueError(
                "model must not contain cross impersonator characters"
            )
        if _contains_division_impostor(self.model):
            # A division-shaped character reads as the slash separator
            # in listings yet names a different model at the endpoint,
            # so it files results under a model nobody can match to the
            # endpoint, as a cross impostor does.
            raise ValueError(
                "model must not contain division impersonator characters"
            )
        if _contains_grave_impostor(self.model):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet names a different model at the
            # endpoint, so it files results under a model nobody can
            # match to the endpoint, as a division impostor does.
            raise ValueError(
                "model must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(self.model):
            # A dollar-shaped character reads as the currency marker in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as a grave impostor does.
            raise ValueError(
                "model must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(self.model):
            # A percent-shaped character reads as the format marker in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as a dollar impostor does.
            raise ValueError(
                "model must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(self.model):
            # An equals-shaped character reads as the assignment separator in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as a percent impostor does.
            raise ValueError(
                "model must not contain equals impersonator characters"
            )
        if _contains_at_impostor(self.model):
            # An at-sign-shaped character reads as the mention marker in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as an equals impostor does.
            raise ValueError(
                "model must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(self.model):
            # A backslash-shaped character reads as the path separator in
            # listings yet names a different model at the endpoint, so it
            # files results under a model nobody can match to the endpoint,
            # as an at-sign impostor does.
            raise ValueError(
                "model must not contain backslash impersonator characters"
            )

        if _contains_decomposed(self.model):
            # A decomposed spelling reads as the
            # composed spelling in listings yet names
            # a different model at the endpoint, so it
            # files results under a model nobody can
            # match to the endpoint, as a grave
            # impostor does. The evaluate guard already
            # rejects the same name from a duck-typed
            # client; the endpoint client must reject
            # it too instead of sending it.
            raise ValueError(
                "model must not contain decomposed impersonator characters"
            )

        try:
            parsed = urlsplit(self.base_url)
        except ValueError as exc:
            # urlsplit rejects a netloc whose
            # characters fold to separators under
            # NFKC (such as a fullwidth slash) or
            # whose bracketed host is invalid: name
            # it as the hostname verdict instead of
            # leaking the stdlib message, as the port
            # check below names its own.
            raise ValueError("base_url hostname is invalid") from exc
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("base_url contains an invalid port") from exc
        hostname = parsed.hostname
        if parsed.scheme not in {"http", "https"} or not hostname or parsed.username or parsed.password:
            raise ValueError("base_url must be an absolute HTTP(S) URL without embedded credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain a query string or fragment")
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in hostname):
            # A Cyrillic lookalike letter in the host
            # reads as the Latin letter it resembles
            # in listings yet names a different host,
            # so the API key would travel to an
            # endpoint nobody can match to the one
            # stated, as a lookalike model name does.
            raise ValueError(
                "base_url hostname must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in hostname):
            # A Greek lookalike letter in the host
            # reads as the Latin letter it resembles
            # in listings yet names a different host,
            # so the API key would travel to an
            # endpoint nobody can match to the one
            # stated, as a Cyrillic lookalike does.
            raise ValueError(
                "base_url hostname must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(hostname):
            # A fullwidth letter or digit in the host
            # reads as the ASCII spelling in listings
            # yet names a different host, so the API
            # key would travel to an endpoint nobody
            # can match to the one stated, as a
            # lookalike letter does.
            raise ValueError(
                "base_url hostname must not contain fullwidth impersonator characters"
            )
        if _contains_dot_impostor(hostname):
            # A full stop variant in the host reads as
            # the dotted spelling in listings yet
            # names different labels, so the API key
            # would travel to an endpoint nobody can
            # match to the one stated, as a fullwidth
            # letter does.
            raise ValueError(
                "base_url hostname must not contain dot impersonator characters"
            )
        if _contains_pipe_impostor(hostname):
            # A pipe-shaped character in the host reads as the shell
            # pipe separator in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a dot impostor does. The
            # check runs ahead of the compatibility and lookalike
            # checks below so the dental click and modifier-letter
            # vertical lines are named as pipes instead of as Latin
            # Extended-B or spacing modifiers.
            raise ValueError(
                "base_url hostname must not contain pipe impersonator characters"
            )
        if _contains_ampersand_impostor(hostname):
            # An ampersand-shaped character in the host reads as the
            # query separator in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a pipe impostor does. The
            # check runs ahead of the compatibility and lookalike
            # checks below so the turned ampersand is named as an
            # ampersand instead of as a letterlike symbol.
            raise ValueError(
                "base_url hostname must not contain ampersand impersonator characters"
            )
        family = _compatibility_impostor_family(hostname)
        if family is not None:
            # A compatibility-folding form in the host
            # reads as the plain spelling in listings
            # yet names a different host, so the API
            # key would travel to an endpoint nobody
            # can match to the one stated, as a
            # fullwidth letter does.
            raise ValueError(
                f"base_url hostname must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(hostname)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"base_url hostname must not contain {family} impersonator characters"
            )
        if any(_is_blank_rendering(char) for char in hostname):
            # A blank-rendering character in the host
            # shows as nothing in listings yet names a
            # different host, so the API key would
            # travel to an endpoint nobody can match
            # to the one stated, as a lookalike does.
            raise ValueError(
                "base_url hostname must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(hostname):
            # An unassigned or private-use character
            # in the host shows as a box or blank in
            # listings yet names a different host, so
            # the API key would travel to an endpoint
            # nobody can match to the one stated, as
            # case identities already refuse it.
            raise ValueError(
                "base_url hostname must not contain unassigned or "
                "private-use characters"
            )
        if _contains_orphan_mark(hostname):
            # An orphan combining mark in the host
            # renders on a dotted placeholder or
            # vanishes in listings yet names a
            # different host the same way.
            raise ValueError(
                "base_url hostname must not contain orphan combining marks"
            )
        if _contains_tilde_impostor(hostname):
            # A tilde-shaped character in the host reads as the home
            # directory marker in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a pipe impostor does. The
            # check runs ahead of the decomposed check below so a
            # combining tilde on a composable letter is named as a
            # tilde instead of as a decomposed spelling.
            raise ValueError(
                "base_url hostname must not contain tilde impersonator characters"
            )
        if _contains_decomposed(hostname):
            # A decomposed spelling reads as the
            # composed spelling in listings yet names
            # a different host, so the API key would
            # travel to an endpoint nobody can match
            # to the one stated, as a tilde impostor
            # does. An internationalised
            # hostname is NFC by definition, so a
            # decomposed one names no valid host.
            raise ValueError(
                "base_url hostname must not contain decomposed impersonator characters"
            )
        if _contains_slash_impostor(hostname):
            # A slash-shaped character in the host
            # reads as a path separator in listings
            # yet names a different host, so the API
            # key would travel to an endpoint nobody
            # can match to the one stated, as a
            # decomposed spelling does.
            raise ValueError(
                "base_url hostname must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(hostname):
            # A dash-shaped character in the host
            # reads as the hyphen in listings yet
            # names a different host, so the API key
            # would travel to an endpoint nobody can
            # match to the one stated, as a slash
            # impostor does: "api-openai.com" with a
            # hyphen lookalike encodes to a different
            # DNS name than the ASCII spelling. A
            # plain hyphen-minus stays valid:
            # hyphenated hostnames use it.
            raise ValueError(
                "base_url hostname must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(hostname):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "base_url hostname must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(hostname):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "base_url hostname must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(hostname):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(hostname):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(hostname):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(hostname):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(hostname):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(hostname):
            # A colon-shaped character in the host reads as the port
            # separator in listings yet names a different host, so the
            # API key would travel to an endpoint nobody can match to
            # the one stated, as an angle impostor does.
            raise ValueError(
                "base_url hostname must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(hostname):
            # A semicolon-shaped character in the host reads as the
            # parameter separator in listings yet names a different
            # host, so the API key would travel to an endpoint nobody
            # can match to the one stated, as a colon impostor does.
            raise ValueError(
                "base_url hostname must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(hostname):
            # A comma-shaped character in the host reads as the list separator
            # in listings yet names a different host, so the API key
            # would travel to an endpoint nobody can match to the one
            # stated, as a semicolon impostor does.
            raise ValueError(
                "base_url hostname must not contain comma impersonator characters"
            )
        if ";" in hostname:
            # An ASCII semicolon in the host reads as the
            # parameter separator in listings yet names a different
            # host, so the API key would travel to an endpoint nobody
            # can match to the one stated, as a semicolon impostor
            # does. A plain ASCII semicolon in the path stays valid:
            # path segments use it.
            raise ValueError(
                "base_url hostname must not contain semicolon characters"
            )
        if "|" in hostname:
            # An ASCII pipe in the host reads as the shell
            # pipe separator in listings yet names a different
            # host, so the API key would travel to an endpoint
            # nobody can match to the one stated, as a pipe
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain pipe characters"
            )
        if "~" in hostname:
            # An ASCII tilde in the host reads as the home
            # directory marker in listings yet names a different
            # host, so the API key would travel to an endpoint
            # nobody can match to the one stated, as a tilde
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain tilde characters"
            )
        if "^" in hostname:
            # An ASCII caret in the host reads as the pattern
            # anchor in listings yet names a different host, so
            # the API key would travel to an endpoint nobody can
            # match to the one stated, as a caret impostor does.
            raise ValueError(
                "base_url hostname must not contain caret characters"
            )
        if "+" in hostname:
            # An ASCII plus in the host reads as the joining mark
            # in listings yet names a different host, so the API
            # key would travel to an endpoint nobody can match to
            # the one stated, as a plus impostor does.
            raise ValueError(
                "base_url hostname must not contain plus characters"
            )
        if "&" in hostname:
            # An ASCII ampersand in the host reads as the query
            # separator in listings yet names a different host, so
            # the API key would travel to an endpoint nobody can
            # match to the one stated, as an ampersand impostor
            # does.
            raise ValueError(
                "base_url hostname must not contain ampersand characters"
            )
        if "!" in hostname:
            # An ASCII exclamation mark in the host reads as the
            # history expansion mark in listings yet names a
            # different host, so the API key would travel to an
            # endpoint nobody can match to the one stated, as an
            # exclamation impostor does.
            raise ValueError(
                "base_url hostname must not contain exclamation characters"
            )
        if "\\" in hostname:
            # An ASCII backslash in the host reads as the path
            # separator in listings yet names a different host, so
            # the API key would travel to an endpoint nobody can
            # match to the one stated, as a slash impostor does.
            raise ValueError(
                "base_url hostname must not contain backslash characters"
            )
        if "`" in hostname:
            # An ASCII backtick in the host reads as the shell
            # substitution mark in listings yet names a different
            # host, so the API key would travel to an endpoint
            # nobody can match to the one stated, as a grave
            # impostor does.
            raise ValueError(
                "base_url hostname must not contain backtick characters"
            )
        if _contains_caret_impostor(hostname):
            # A caret-shaped character in the host reads as the
            # pattern anchor in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a tilde impostor does.
            raise ValueError(
                "base_url hostname must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(hostname):
            # A hash-shaped character in the host reads as the
            # fragment marker in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a caret impostor does.
            raise ValueError(
                "base_url hostname must not contain hash impersonator characters"
            )
        if _contains_question_impostor(hostname):
            # A question-shaped character in the host reads as the
            # query marker in listings yet names a different host, so
            # the API key would travel to an endpoint nobody can match
            # to the one stated, as an ampersand impostor does.
            raise ValueError(
                "base_url hostname must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(hostname):
            # An exclamation-shaped character in the host reads as the
            # history expansion mark in listings yet names a different
            # host, so the API key would travel to an endpoint nobody
            # can match to the one stated, as a question impostor does.
            raise ValueError(
                "base_url hostname must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(hostname):
            # A plus-shaped character in the host reads as the joining
            # mark in listings yet names a different host, so the API
            # key would travel to an endpoint nobody can match to the
            # one stated, as an exclamation impostor does.
            raise ValueError(
                "base_url hostname must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(hostname):
            # A cross-shaped character in the host reads as the letter
            # x joining mark in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a plus impostor does.
            raise ValueError(
                "base_url hostname must not contain cross impersonator characters"
            )
        if _contains_division_impostor(hostname):
            # A division-shaped character in the host reads as the
            # slash separator in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as a cross impostor does.
            raise ValueError(
                "base_url hostname must not contain division impersonator characters"
            )
        if _contains_grave_impostor(hostname):
            # A grave-shaped character in the host reads as the shell
            # substitution backtick in listings yet names a different
            # host, so the API key would travel to an endpoint nobody
            # can match to the one stated, as a division impostor does.
            raise ValueError(
                "base_url hostname must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(hostname):
            # A dollar-shaped character in the host reads as the currency marker
            # in listings yet names a different host, so the API key
            # would travel to an endpoint nobody can match to the one
            # stated, as a grave impostor does.
            raise ValueError(
                "base_url hostname must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(hostname):
            # A percent-shaped character in the host reads as the format marker
            # in listings yet names a different host, so the API key
            # would travel to an endpoint nobody can match to the one
            # stated, as a dollar impostor does.
            raise ValueError(
                "base_url hostname must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(hostname):
            # A equals-shaped character in the host reads as the assignment separator
            # in listings yet names a different host, so the API key
            # would travel to an endpoint nobody can match to the one
            # stated, as a percent impostor does.
            raise ValueError(
                "base_url hostname must not contain equals impersonator characters"
            )
        if _contains_at_impostor(hostname):
            # An at-sign-shaped character in the host reads as the
            # mention marker in listings yet names a different host,
            # so the API key would travel to an endpoint nobody can
            # match to the one stated, as an equals impostor does.
            # The fullwidth form already fails the endpoint parse in
            # the host; the check keeps the verdict named if that
            # parse ever lets it through.
            raise ValueError(
                "base_url hostname must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(hostname):
            # A backslash-shaped character in the host reads as the path separator
            # in listings yet names a different host, so the API key
            # would travel to an endpoint nobody can match to the one
            # stated, as an at-sign impostor does.
            raise ValueError(
                "base_url hostname must not contain backslash impersonator characters"
            )
        # The path is the other half of the endpoint
        # identity: the hostname checks above cover
        # only the host, so a lookalike in the path
        # reads as the stated path yet routes the
        # request (and the API key) to a different
        # path. Legitimate non-ASCII path text stays
        # valid, as other Cyrillic letters stay valid
        # in the hostname: only the families that read
        # as ASCII in listings are rejected.
        path = parsed.path
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in path):
            raise ValueError(
                "base_url path must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in path):
            raise ValueError(
                "base_url path must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(path):
            raise ValueError(
                "base_url path must not contain fullwidth impersonator characters"
            )
        if _contains_dot_impostor(path):
            raise ValueError(
                "base_url path must not contain dot impersonator characters"
            )
        if _contains_pipe_impostor(path):
            # A pipe-shaped character in the path reads as the shell
            # pipe separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a dot
            # impostor does. The check runs ahead of the
            # compatibility and lookalike checks below so the dental
            # click and modifier-letter vertical lines are named as
            # pipes instead of as Latin Extended-B or spacing
            # modifiers.
            raise ValueError(
                "base_url path must not contain pipe impersonator characters"
            )
        if _contains_ampersand_impostor(path):
            # An ampersand-shaped character in the path reads as the
            # query separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a pipe
            # impostor does. The check runs ahead of the compatibility
            # and lookalike checks below so the turned ampersand is
            # named as an ampersand instead of as a letterlike symbol.
            raise ValueError(
                "base_url path must not contain ampersand impersonator characters"
            )
        family = _compatibility_impostor_family(path)
        if family is not None:
            raise ValueError(
                f"base_url path must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(path)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"base_url path must not contain {family} impersonator characters"
            )
        if any(_is_blank_rendering(char) for char in path):
            raise ValueError(
                "base_url path must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(path):
            # An unassigned or private-use character
            # in the path shows as a box or blank in
            # listings yet routes the request to a
            # different path, so the API key would
            # travel to an endpoint nobody can match
            # to the one stated, as in the hostname.
            raise ValueError(
                "base_url path must not contain unassigned or "
                "private-use characters"
            )
        if _contains_orphan_mark(path):
            # An orphan combining mark in the path
            # renders on a dotted placeholder or
            # vanishes in listings yet routes the
            # request to a different path the same
            # way. A mark riding on a letter stays.
            raise ValueError(
                "base_url path must not contain orphan combining marks"
            )
        if _contains_tilde_impostor(path):
            # A tilde-shaped character in the path reads as the home
            # directory marker in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a pipe
            # impostor does. The check runs ahead of the decomposed
            # check below so a combining tilde on a composable letter
            # is named as a tilde instead of as a decomposed spelling.
            raise ValueError(
                "base_url path must not contain tilde impersonator characters"
            )
        if _contains_decomposed(path):
            raise ValueError(
                "base_url path must not contain decomposed impersonator characters"
            )
        if _contains_slash_impostor(path):
            raise ValueError(
                "base_url path must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(path):
            # A dash-shaped character in the path
            # reads as the hyphen in listings yet
            # routes the request to a different path,
            # so the API key would travel to an
            # endpoint nobody can match to the one
            # stated, as a slash impostor does. A
            # plain hyphen-minus stays valid:
            # hyphenated path segments use it.
            raise ValueError(
                "base_url path must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(path):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "base_url path must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(path):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "base_url path must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(path):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "base_url path must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(path):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "base_url path must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(path):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "base_url path must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(path):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "base_url path must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(path):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "base_url path must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(path):
            # A colon-shaped character in the path reads as the port
            # separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as an
            # angle impostor does.
            raise ValueError(
                "base_url path must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(path):
            # A semicolon-shaped character in the path reads as the
            # parameter separator in listings yet routes the request
            # to a different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # colon impostor does.
            raise ValueError(
                "base_url path must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(path):
            # A comma-shaped character in the path reads as the list separator
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as a semicolon impostor does.
            raise ValueError(
                "base_url path must not contain comma impersonator characters"
            )
        if "|" in path:
            # An ASCII pipe in the path reads as the shell
            # pipe separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a pipe
            # impostor does.
            raise ValueError(
                "base_url path must not contain pipe characters"
            )
        if "~" in path:
            # An ASCII tilde in the path reads as the home
            # directory marker in listings yet routes the request to
            # a different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # tilde impostor does.
            raise ValueError(
                "base_url path must not contain tilde characters"
            )
        if "^" in path:
            # An ASCII caret in the path reads as the pattern
            # anchor in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # caret impostor does.
            raise ValueError(
                "base_url path must not contain caret characters"
            )
        if "+" in path:
            # An ASCII plus in the path reads as the joining mark
            # in listings yet routes the request to a different
            # path, so the API key would travel to an endpoint
            # nobody can match to the one stated, as a plus
            # impostor does.
            raise ValueError(
                "base_url path must not contain plus characters"
            )
        if "&" in path:
            # An ASCII ampersand in the path reads as the query
            # separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as an
            # ampersand impostor does.
            raise ValueError(
                "base_url path must not contain ampersand characters"
            )
        if "!" in path:
            # An ASCII exclamation mark in the path reads as the
            # history expansion mark in listings yet routes the
            # request to a different path, so the API key would
            # travel to an endpoint nobody can match to the one
            # stated, as an exclamation impostor does.
            raise ValueError(
                "base_url path must not contain exclamation characters"
            )
        if "\\" in path:
            # An ASCII backslash in the path reads as the path
            # separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # slash impostor does.
            raise ValueError(
                "base_url path must not contain backslash characters"
            )
        if "`" in path:
            # An ASCII backtick in the path reads as the shell
            # substitution mark in listings yet routes the request
            # to a different path, so the API key would travel to
            # an endpoint nobody can match to the one stated, as a
            # grave impostor does.
            raise ValueError(
                "base_url path must not contain backtick characters"
            )
        if _contains_caret_impostor(path):
            # A caret-shaped character in the path reads as the
            # pattern anchor in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a tilde
            # impostor does.
            raise ValueError(
                "base_url path must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(path):
            # A hash-shaped character in the path reads as the
            # fragment marker in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a caret
            # impostor does.
            raise ValueError(
                "base_url path must not contain hash impersonator characters"
            )
        if _contains_question_impostor(path):
            # A question-shaped character in the path reads as the
            # query marker in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as an
            # ampersand impostor does.
            raise ValueError(
                "base_url path must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(path):
            # An exclamation-shaped character in the path reads as the
            # history expansion mark in listings yet routes the request
            # to a different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # question impostor does.
            raise ValueError(
                "base_url path must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(path):
            # A plus-shaped character in the path reads as the joining
            # mark in listings yet routes the request to a different
            # path, so the API key would travel to an endpoint nobody
            # can match to the one stated, as an exclamation impostor
            # does.
            raise ValueError(
                "base_url path must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(path):
            # A cross-shaped character in the path reads as the letter
            # x joining mark in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a plus
            # impostor does.
            raise ValueError(
                "base_url path must not contain cross impersonator characters"
            )
        if _contains_division_impostor(path):
            # A division-shaped character in the path reads as the
            # slash separator in listings yet routes the request to a
            # different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a cross
            # impostor does.
            raise ValueError(
                "base_url path must not contain division impersonator characters"
            )
        if _contains_grave_impostor(path):
            # A grave-shaped character in the path reads as the shell
            # substitution backtick in listings yet routes the request
            # to a different path, so the API key would travel to an
            # endpoint nobody can match to the one stated, as a
            # division impostor does.
            raise ValueError(
                "base_url path must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(path):
            # A dollar-shaped character in the path reads as the currency marker
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as a grave impostor does.
            raise ValueError(
                "base_url path must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(path):
            # A percent-shaped character in the path reads as the format marker
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as a dollar impostor does.
            raise ValueError(
                "base_url path must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(path):
            # A equals-shaped character in the path reads as the assignment separator
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as a percent impostor does.
            raise ValueError(
                "base_url path must not contain equals impersonator characters"
            )
        if _contains_at_impostor(path):
            # A at-sign-shaped character in the path reads as the mention marker
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as an equals impostor does.
            raise ValueError(
                "base_url path must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(path):
            # A backslash-shaped character in the path reads as the path separator
            # in listings yet routes the request to a different path, so
            # the API key would travel to an endpoint nobody can match to
            # the one stated, as an at-sign impostor does.
            raise ValueError(
                "base_url path must not contain backslash impersonator characters"
            )
        if parsed.scheme == "http":
            hostname = parsed.hostname.lower().rstrip(".")
            loopback = hostname == "localhost" or hostname.endswith(".localhost")
            try:
                loopback = loopback or ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                pass
            if not loopback:
                raise ValueError("HTTP model endpoints are allowed only on loopback; use HTTPS for remote endpoints")
        # A Decimal or Fraction timeout is a stored
        # number, as the gates accept: judge finiteness
        # and range on the stored value, then keep the
        # float the transport takes.
        if isinstance(timeout, bool) or not isinstance(
            timeout, (int, float, Decimal, Fraction)
        ):
            raise ValueError("timeout must be between 1 and 300 seconds")
        if isinstance(timeout, float) and not math.isfinite(timeout):
            raise ValueError("timeout must be between 1 and 300 seconds")
        if isinstance(timeout, Decimal) and not timeout.is_finite():
            raise ValueError("timeout must be between 1 and 300 seconds")
        if not 1 <= timeout <= 300:
            raise ValueError("timeout must be between 1 and 300 seconds")
        self.timeout = float(timeout)
        if not self.model:
            raise ValueError("Set GRAVION_MODEL to the model identifier supported by your endpoint")
        if not isinstance(self.api_key, str):
            raise ValueError("API key must be a string")
        if any(
            char.isspace()
            or ord(char) < 32
            or ord(char) == 127
            or unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for char in self.api_key
        ):
            # The key travels in an Authorization header:
            # whitespace or control characters would break
            # the header or smuggle a second one, and a
            # format character is invisible in every log
            # while naming a different credential, so the
            # malformed key fails here instead of at the
            # transport.
            raise ValueError("API key must not contain whitespace or control characters")

    def complete(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")
        if any(0xD800 <= ord(char) <= 0xDFFF for char in prompt):
            # A lone surrogate has no UTF-8 encoding:
            # json.dumps escapes it and the endpoint
            # receives a prompt no report write can
            # reproduce, so it fails here as the local
            # fallback refuses the same character.
            raise ValueError("Prompt must not contain lone surrogates")
        if not any(
            not char.isspace()
            and unicodedata.category(char)
            not in ("Cc", "Cf", "Cs", "Zl", "Zp")
            and not _is_blank_rendering(char)
            for char in prompt
        ):
            # Whitespace is not the only blank spelling:
            # an invisible-only or blank-rendering-only
            # prompt passed strip() and was sent to the
            # endpoint as a real request measuring
            # nothing, as a whitespace prompt already
            # fails here. Invisible characters beside
            # visible text stay: joiners carry real
            # spelling in many scripts.
            raise ValueError("Prompt must contain visible text")
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "Gravion-Trainner/0.3.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload, headers=headers, method="POST"
        )
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=self.timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise RuntimeError("Model endpoint response exceeded the 10 MiB safety limit")
            # A response object repeating a key keeps
            # only its last value under a plain decode,
            # so an earlier choices entry would vanish
            # silently: reject it as the dataset loader
            # rejects repeated keys.
            body = json.loads(
                data.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys
            )
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError) as exc:
            raise RuntimeError(f"Model endpoint request failed: {exc.__class__.__name__}") from exc

        try:
            if isinstance(body, dict) and body.get("error") is not None:
                # A reply carrying an error payload is a
                # failed request even when choices and
                # text sit beside it: returning that text
                # scores the failure as a clean answer,
                # and an error-only reply otherwise fails
                # as a generic broken shape that hides the
                # endpoint reported an error. The error
                # payload itself is not echoed. A null or
                # omitted error field stays accepted, as
                # compatible runtimes may send one.
                raise RuntimeError("Model endpoint returned an error")
            if isinstance(body, dict):
                def _reject_unreadable_identity(
                    value: Any, label: str
                ) -> None:
                    # A provenance identity carrying an
                    # unassigned, private-use or
                    # orphan-mark character is non-blank
                    # text yet shows as a box, blank or
                    # placeholder in listings, so the
                    # reply's provenance cannot be read
                    # or matched, as case identities and
                    # the requested model name already
                    # refuse it by name. A real unicode
                    # identity, a mark riding on its
                    # letter included, stays accepted.
                    if not isinstance(value, str):
                        return
                    if _contains_unassigned_or_private_use(value):
                        raise TypeError(
                            f"response {label} must not contain "
                            "unassigned or private-use characters"
                        )
                    if _contains_orphan_mark(value):
                        raise TypeError(
                            f"response {label} must not contain "
                            "orphan combining marks"
                        )

                for identity_field in ("model", "object"):
                    identity = body.get(identity_field)
                    if identity is not None and (
                        not isinstance(identity, str) or not identity.strip()
                    ):
                        # A response identity field that is
                        # present but not usable text names a
                        # reply whose provenance cannot be
                        # read: scoring its text files the
                        # answer under the requested model on
                        # no evidence. Any non-blank identity
                        # string stays accepted, as endpoints
                        # canonicalise model aliases and may
                        # spell the object type their own way;
                        # omitted and null fields stay accepted
                        # too, as compatible runtimes may send
                        # neither.
                        raise TypeError(
                            f"response {identity_field} identity is not text"
                        )
                    _reject_unreadable_identity(
                        identity, f"{identity_field} identity"
                    )
                response_id = body.get("id")
                if response_id is not None and (
                    not isinstance(response_id, str) or not response_id.strip()
                ):
                    # A response id that is present but not
                    # usable text names a reply whose record
                    # cannot be matched to the request, as a
                    # malformed identity field does: scoring
                    # its text files the answer under a
                    # provenance nobody can trace. A non-blank
                    # id, and a null or omitted id, stay
                    # accepted, as compatible runtimes may
                    # send neither.
                    raise TypeError("response id is not text")
                _reject_unreadable_identity(response_id, "id")
                created = body.get("created")
                if created is not None and (
                    isinstance(created, bool)
                    or not isinstance(created, int)
                    or created < 0
                ):
                    # A creation stamp that is not a
                    # non-negative epoch second cannot be
                    # read as when the reply was made:
                    # ignoring it beside real text scores a
                    # reply whose timing state is broken as
                    # a clean answer. A non-negative integer,
                    # and a null or omitted stamp, stay
                    # accepted.
                    raise TypeError("response created is not a timestamp")
                fingerprint = body.get("system_fingerprint")
                if fingerprint is not None and (
                    not isinstance(fingerprint, str) or not fingerprint.strip()
                ):
                    # A system fingerprint that is present
                    # but not usable text names a reply
                    # whose serving configuration cannot be
                    # read, as a malformed response id does:
                    # scoring its text files the answer
                    # under a provenance nobody can trace to
                    # the configuration that produced it. A
                    # non-blank fingerprint, and a null or
                    # omitted one, stay accepted, as
                    # compatible runtimes may send neither.
                    raise TypeError("response system_fingerprint is not text")
                _reject_unreadable_identity(
                    fingerprint, "system_fingerprint"
                )
                service_tier = body.get("service_tier")
                if service_tier is not None and (
                    not isinstance(service_tier, str)
                    or not service_tier.strip()
                ):
                    # A service tier that is present but
                    # not usable text names a reply whose
                    # serving class cannot be read, as a
                    # malformed system fingerprint does:
                    # scoring its text files the answer
                    # under a provenance nobody can trace
                    # to the tier that produced it. Any
                    # non-blank tier string stays accepted,
                    # as compatible runtimes may spell
                    # their tiers their own way; a null or
                    # omitted tier stays accepted too.
                    raise TypeError("response service_tier is not text")
                _reject_unreadable_identity(service_tier, "service_tier")
                for provenance_field in (
                    "provider",
                    "request_id",
                    "generation_id",
                ):
                    provenance = body.get(provenance_field)
                    if provenance is not None and (
                        not isinstance(provenance, str)
                        or not provenance.strip()
                    ):
                        # A routing provenance field that is
                        # present but not usable text names a
                        # reply whose serving route cannot be
                        # read, as a malformed service tier
                        # does: ignoring it beside real text
                        # scores a reply under a provenance
                        # nobody can trace to the route that
                        # produced it. Any non-blank value,
                        # and a null or omitted field, stay
                        # accepted, as compatible runtimes
                        # may send neither.
                        raise TypeError(
                            f"response {provenance_field} is not text"
                        )
                    _reject_unreadable_identity(
                        provenance, provenance_field
                    )
                metadata = body.get("metadata")
                if metadata is not None and not isinstance(metadata, dict):
                    # Metadata that is not an object cannot
                    # be read as the reply's attached state,
                    # as a malformed usage field cannot:
                    # ignoring it beside real text scores a
                    # reply whose attached state is broken
                    # as a clean answer. An object (even an
                    # empty one, with any inner fields), and
                    # a null or omitted field, stay
                    # accepted, as compatible runtimes may
                    # attach their own shapes.
                    raise TypeError("response metadata is not an object")
                warnings = body.get("warnings")
                if warnings is not None:
                    # Warnings that are not a list of
                    # non-blank text or non-empty objects,
                    # or whose inner message, type or code
                    # fields are malformed, carry a warning
                    # state that cannot be read: ignoring
                    # them beside real text scores a reply
                    # whose warning state is broken as a
                    # clean answer. A list of warning text
                    # or objects, an empty list, and a null
                    # or omitted field stay accepted, as
                    # compatible runtimes spell their
                    # warnings either way, and unknown extra
                    # fields stay accepted too.
                    if not isinstance(warnings, list) or any(
                        not (
                            (isinstance(entry, str) and entry.strip())
                            or (isinstance(entry, dict) and entry)
                        )
                        for entry in warnings
                    ):
                        raise TypeError("response warnings are not a list")
                    for entry in warnings:
                        if not isinstance(entry, dict):
                            continue
                        for text_field in ("message", "type"):
                            value = entry.get(text_field)
                            if value is not None and (
                                not isinstance(value, str)
                                or not value.strip()
                            ):
                                raise TypeError(
                                    f"response warnings {text_field} "
                                    "is not text"
                                )
                            if text_field == "type":
                                # The warning type is an
                                # identity, not free text:
                                # an unassigned, private-use
                                # or orphan-mark type shows
                                # as a box, blank or
                                # placeholder yet names a
                                # different warning state.
                                # The message stays free.
                                _reject_unreadable_identity(
                                    value, "warnings type"
                                )
                        code = entry.get("code")
                        if code is not None and not (
                            (isinstance(code, str) and code.strip())
                            or (
                                isinstance(code, int)
                                and not isinstance(code, bool)
                                and code >= 0
                            )
                        ):
                            raise TypeError(
                                "response warnings code is not a code"
                            )
                        # A text warning code is likewise an
                        # identity: refuse the unreadable
                        # spellings by name, as the type
                        # above. Numeric codes stay valid.
                        _reject_unreadable_identity(
                            code, "warnings code"
                        )
                usage = body.get("usage")
                if usage is not None and not isinstance(usage, dict):
                    # A usage field that is not an object
                    # cannot be read as the reply's token
                    # accounting: ignoring it beside real
                    # text scores a reply whose cost state
                    # is broken as a clean answer. An object
                    # (even an empty one), and a null or
                    # omitted usage field, stay accepted.
                    raise TypeError("response usage is not an object")
                if isinstance(usage, dict):
                    # The input/output spelling names the
                    # same token accounting as the
                    # prompt/completion spelling: malformed
                    # counts there are the same broken cost
                    # state. Valid counts, and null or
                    # omitted counts, stay accepted, as
                    # compatible runtimes may send either
                    # spelling or neither.
                    for count_field in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "input_tokens",
                        "output_tokens",
                    ):
                        if count_field not in usage:
                            continue
                        count = usage[count_field]
                        if count is None:
                            continue
                        if (
                            isinstance(count, bool)
                            or not isinstance(count, int)
                            or count < 0
                        ):
                            # A token count that is not a
                            # non-negative integer is broken
                            # accounting, not a zero: ignoring
                            # it beside real text would file
                            # the answer with costs nobody can
                            # read. Omitted counts and other
                            # usage detail fields stay accepted.
                            raise TypeError(
                                f"response usage {count_field} is not a count"
                            )
                    for details_field, detail_counts in (
                        (
                            "prompt_tokens_details",
                            ("cached_tokens", "audio_tokens"),
                        ),
                        (
                            "completion_tokens_details",
                            (
                                "reasoning_tokens",
                                "audio_tokens",
                                "accepted_prediction_tokens",
                                "rejected_prediction_tokens",
                            ),
                        ),
                        (
                            "input_tokens_details",
                            (
                                "cached_tokens",
                                "audio_tokens",
                                "cache_creation_tokens",
                                "cache_read_tokens",
                                "text_tokens",
                                "image_tokens",
                            ),
                        ),
                        (
                            "output_tokens_details",
                            (
                                "reasoning_tokens",
                                "audio_tokens",
                                "text_tokens",
                                "accepted_prediction_tokens",
                                "rejected_prediction_tokens",
                            ),
                        ),
                        (
                            "input_token_details",
                            (
                                "cached_tokens",
                                "audio_tokens",
                                "cache_creation_tokens",
                                "cache_read_tokens",
                                "text_tokens",
                                "image_tokens",
                            ),
                        ),
                        (
                            "output_token_details",
                            (
                                "reasoning_tokens",
                                "audio_tokens",
                                "text_tokens",
                                "accepted_prediction_tokens",
                                "rejected_prediction_tokens",
                            ),
                        ),
                    ):
                        details = usage.get(details_field)
                        if details is None:
                            continue
                        if not isinstance(details, dict):
                            # A token-details field that is
                            # not an object cannot be read
                            # as the reply's detailed token
                            # accounting, as a malformed
                            # usage field cannot: ignoring
                            # it beside real text scores a
                            # reply whose cost breakdown is
                            # broken as a clean answer. An
                            # object (even an empty one),
                            # and a null or omitted field,
                            # stay accepted.
                            raise TypeError(
                                f"response usage {details_field} is not an object"
                            )
                        for count_field in detail_counts:
                            if count_field not in details:
                                continue
                            count = details[count_field]
                            if count is None:
                                continue
                            if (
                                isinstance(count, bool)
                                or not isinstance(count, int)
                                or count < 0
                            ):
                                # A detailed token count
                                # that is not a non-negative
                                # integer is broken
                                # accounting, not a zero, as
                                # a malformed top-level count
                                # is. Omitted counts and
                                # other detail fields stay
                                # accepted.
                                raise TypeError(
                                    f"response usage {details_field} "
                                    f"{count_field} is not a count"
                                )
                    # The cost spelling names the same
                    # accounting as the token counts: a
                    # malformed cost, bring-your-own-key
                    # flag, cost breakdown, server-tool
                    # count or cache-creation count beside
                    # real text is broken cost state, and
                    # ignoring it scores the reply as a
                    # clean answer. Valid, empty, null and
                    # omitted fields and unknown extra
                    # fields stay accepted, as compatible
                    # runtimes may send any of those shapes.
                    cost = usage.get("cost")
                    if cost is not None and (
                        isinstance(cost, bool)
                        or not isinstance(cost, (int, float))
                        or not math.isfinite(cost)
                        or cost < 0
                    ):
                        raise TypeError("response usage cost is not a cost")
                    is_byok = usage.get("is_byok")
                    if is_byok is not None and not isinstance(is_byok, bool):
                        raise TypeError(
                            "response usage is_byok is not a boolean"
                        )
                    cost_details = usage.get("cost_details")
                    if cost_details is not None:
                        if not isinstance(cost_details, dict):
                            raise TypeError(
                                "response usage cost_details is not an object"
                            )
                        for cost_field in (
                            "upstream_inference_cost",
                            "upstream_inference_prompt_cost",
                            "upstream_inference_completions_cost",
                        ):
                            value = cost_details.get(cost_field)
                            if value is not None and (
                                isinstance(value, bool)
                                or not isinstance(value, (int, float))
                                or not math.isfinite(value)
                                or value < 0
                            ):
                                raise TypeError(
                                    "response usage cost_details "
                                    f"{cost_field} is not a cost"
                                )
                    for counts_field, count_fields in (
                        (
                            "server_tool_use",
                            ("web_search_requests", "web_fetch_requests"),
                        ),
                        (
                            "cache_creation",
                            (
                                "ephemeral_5m_input_tokens",
                                "ephemeral_1h_input_tokens",
                            ),
                        ),
                    ):
                        counts = usage.get(counts_field)
                        if counts is None:
                            continue
                        if not isinstance(counts, dict):
                            raise TypeError(
                                f"response usage {counts_field} is not an object"
                            )
                        for count_field in count_fields:
                            count = counts.get(count_field)
                            if count is not None and (
                                isinstance(count, bool)
                                or not isinstance(count, int)
                                or count < 0
                            ):
                                raise TypeError(
                                    f"response usage {counts_field} "
                                    f"{count_field} is not a count"
                                )
                prompt_filter_results = body.get("prompt_filter_results")
                if prompt_filter_results is not None:
                    # Prompt filter results that are not a
                    # list of non-empty objects, or whose
                    # prompt index or inner filter fields
                    # are malformed, carry a filtering
                    # state that cannot be read: ignoring
                    # them beside real text scores a reply
                    # whose safety state is broken as a
                    # clean answer. A list of result
                    # objects, an empty list, and a null or
                    # omitted field stay accepted, as
                    # compatible runtimes may send neither,
                    # and unknown extra fields stay
                    # accepted too.
                    if not isinstance(prompt_filter_results, list) or any(
                        not isinstance(entry, dict) or not entry
                        for entry in prompt_filter_results
                    ):
                        raise TypeError(
                            "response prompt_filter_results is not a list"
                        )
                    for entry in prompt_filter_results:
                        prompt_index = entry.get("prompt_index")
                        if prompt_index is not None and (
                            isinstance(prompt_index, bool)
                            or not isinstance(prompt_index, int)
                            or prompt_index < 0
                        ):
                            raise TypeError(
                                "response prompt_filter_results "
                                "prompt_index is not an index"
                            )
                        _validate_content_filter_results(
                            entry.get("content_filter_results"),
                            "response prompt_filter_results",
                        )
                prompt_logprobs = body.get("prompt_logprobs")
                if prompt_logprobs is not None:
                    # Prompt logprobs that are not a list
                    # of null or per-token probability
                    # objects, or whose inner logprob,
                    # rank or decoded_token fields are
                    # malformed, carry a probability state
                    # that cannot be read, as malformed
                    # choice logprobs do: ignoring them
                    # beside real text scores a reply whose
                    # probability state is broken as a
                    # clean answer. A list of null or
                    # object entries (an empty object
                    # included), an empty list, and a null
                    # or omitted field stay accepted, as
                    # compatible runtimes may send neither,
                    # and unknown extra fields stay
                    # accepted too.
                    if not isinstance(prompt_logprobs, list) or any(
                        entry is not None and not isinstance(entry, dict)
                        for entry in prompt_logprobs
                    ):
                        raise TypeError(
                            "response prompt_logprobs is not a list"
                        )
                    for entry in prompt_logprobs:
                        if entry is None:
                            continue
                        for probability in entry.values():
                            if not isinstance(probability, dict):
                                raise TypeError(
                                    "response prompt_logprobs entry "
                                    "is not an object"
                                )
                            logprob = probability.get("logprob")
                            if logprob is not None and (
                                isinstance(logprob, bool)
                                or not isinstance(logprob, (int, float))
                                or not math.isfinite(logprob)
                            ):
                                raise TypeError(
                                    "response prompt_logprobs logprob "
                                    "is not a number"
                                )
                            rank = probability.get("rank")
                            if rank is not None and (
                                isinstance(rank, bool)
                                or not isinstance(rank, int)
                                or rank < 0
                            ):
                                raise TypeError(
                                    "response prompt_logprobs rank "
                                    "is not a rank"
                                )
                            decoded = probability.get("decoded_token")
                            if decoded is not None and not isinstance(
                                decoded, str
                            ):
                                raise TypeError(
                                    "response prompt_logprobs "
                                    "decoded_token is not text"
                                )
                timings = body.get("timings")
                if timings is not None:
                    # Timings that are not an object, or
                    # whose known count and duration fields
                    # are malformed, carry a serving-speed
                    # state that cannot be read, as
                    # malformed usage accounting cannot:
                    # ignoring them beside real text scores
                    # a reply whose timing state is broken
                    # as a clean answer. An object (even an
                    # empty one, with unknown extra fields),
                    # and a null or omitted field, stay
                    # accepted, as compatible runtimes may
                    # send neither.
                    if not isinstance(timings, dict):
                        raise TypeError(
                            "response timings is not an object"
                        )
                    for count_field in (
                        "cache_n",
                        "prompt_n",
                        "predicted_n",
                        "draft_n",
                        "draft_n_accepted",
                    ):
                        count = timings.get(count_field)
                        if count is not None and (
                            isinstance(count, bool)
                            or not isinstance(count, int)
                            or count < 0
                        ):
                            raise TypeError(
                                f"response timings {count_field} "
                                "is not a count"
                            )
                    for duration_field in (
                        "prompt_ms",
                        "prompt_per_token_ms",
                        "prompt_per_second",
                        "predicted_ms",
                        "predicted_per_token_ms",
                        "predicted_per_second",
                    ):
                        duration = timings.get(duration_field)
                        if duration is not None and (
                            isinstance(duration, bool)
                            or not isinstance(duration, (int, float))
                            or not math.isfinite(duration)
                            or duration < 0
                        ):
                            raise TypeError(
                                f"response timings {duration_field} "
                                "is not a duration"
                            )
                citations = body.get("citations")
                if citations is not None and (
                    not isinstance(citations, list)
                    or any(
                        not (
                            (isinstance(citation, str) and citation.strip())
                            or (isinstance(citation, dict) and citation)
                        )
                        for citation in citations
                    )
                ):
                    # Top-level citations that are not a
                    # list of non-blank text or non-empty
                    # objects cannot be read as the reply's
                    # sources, as malformed message
                    # citations cannot: ignoring them
                    # beside real text scores a reply whose
                    # citation state is broken as a clean
                    # answer. A list of citation text or
                    # objects, an empty list, and a null or
                    # omitted field stay accepted, as
                    # compatible runtimes spell their
                    # citations either way, and unknown
                    # extra fields stay accepted too.
                    raise TypeError("response citations are not a list")
                if isinstance(citations, list):
                    _validate_annotation_inner_fields(
                        citations, "response", label="citation"
                    )
                _validate_source_entries(
                    body.get("search_results"),
                    "search_results",
                    "search result",
                )
                _validate_source_entries(
                    body.get("sources"), "sources", "source"
                )
                _validate_source_entries(
                    body.get("references"), "references", "reference"
                )
                _validate_source_entries(
                    body.get("retrieval_results"),
                    "retrieval_results",
                    "retrieval result",
                )
                _validate_source_entries(
                    body.get("annotations"), "annotations", "annotation"
                )
                _validate_source_entries(
                    body.get("documents"), "documents", "document"
                )
                _validate_source_entries(
                    body.get("grounding"), "grounding", "grounding"
                )
                _validate_source_entries(
                    body.get("web_search_results"),
                    "web_search_results",
                    "web search result",
                )
                _validate_source_entries(
                    body.get("evidence"), "evidence", "evidence"
                )
                _validate_source_entries(
                    body.get("context"), "context", "context"
                )
                _validate_source_entries(
                    body.get("retrieved_documents"),
                    "retrieved_documents",
                    "retrieved document",
                )
                _validate_source_entries(
                    body.get("chunks"), "chunks", "chunk"
                )
                _validate_source_entries(
                    body.get("passages"), "passages", "passage"
                )
                _validate_source_entries(
                    body.get("retrieved_passages"),
                    "retrieved_passages",
                    "retrieved passage",
                )
                _validate_source_entries(
                    body.get("source_documents"),
                    "source_documents",
                    "source document",
                )
                _validate_source_entries(
                    body.get("supporting_evidence"),
                    "supporting_evidence",
                    "supporting evidence",
                )
                _validate_source_entries(
                    body.get("retrieved_context"),
                    "retrieved_context",
                    "retrieved context",
                )
                _validate_source_entries(
                    body.get("retrieved_chunks"),
                    "retrieved_chunks",
                    "retrieved chunk",
                )
                _validate_source_entries(
                    body.get("supporting_documents"),
                    "supporting_documents",
                    "supporting document",
                )
                _validate_source_entries(
                    body.get("context_chunks"),
                    "context_chunks",
                    "context chunk",
                )
                _validate_source_entries(
                    body.get("source_passages"),
                    "source_passages",
                    "source passage",
                )
                _validate_source_entries(
                    body.get("supporting_passages"),
                    "supporting_passages",
                    "supporting passage",
                )
                _validate_source_entries(
                    body.get("retrieved_sources"),
                    "retrieved_sources",
                    "retrieved source",
                )
                _validate_source_entries(
                    body.get("source_chunks"),
                    "source_chunks",
                    "source chunk",
                )
                _validate_source_entries(
                    body.get("context_documents"),
                    "context_documents",
                    "context document",
                )
                _validate_source_entries(
                    body.get("supporting_chunks"),
                    "supporting_chunks",
                    "supporting chunk",
                )
                _validate_source_entries(
                    body.get("retrieved_evidence"),
                    "retrieved_evidence",
                    "retrieved evidence",
                )
                _validate_source_entries(
                    body.get("supporting_sources"),
                    "supporting_sources",
                    "supporting source",
                )
                _validate_source_entries(
                    body.get("context_passages"),
                    "context_passages",
                    "context passage",
                )
                _validate_source_entries(
                    body.get("source_evidence"),
                    "source_evidence",
                    "source evidence",
                )
                _validate_source_entries(
                    body.get("context_evidence"),
                    "context_evidence",
                    "context evidence",
                )
                _validate_source_entries(
                    body.get("context_sources"),
                    "context_sources",
                    "context source",
                )
                _validate_source_entries(
                    body.get("evidence_chunks"),
                    "evidence_chunks",
                    "evidence chunk",
                )
                _validate_source_entries(
                    body.get("evidence_sources"),
                    "evidence_sources",
                    "evidence source",
                )
                _validate_source_entries(
                    body.get("evidence_passages"),
                    "evidence_passages",
                    "evidence passage",
                )
                _validate_source_entries(
                    body.get("evidence_documents"),
                    "evidence_documents",
                    "evidence document",
                )
                _validate_source_entries(
                    body.get("evidence_references"),
                    "evidence_references",
                    "evidence reference",
                )
                _validate_source_entries(
                    body.get("context_references"),
                    "context_references",
                    "context reference",
                )
                _validate_source_entries(
                    body.get("source_references"),
                    "source_references",
                    "source reference",
                )
                _validate_source_entries(
                    body.get("supporting_references"),
                    "supporting_references",
                    "supporting reference",
                )
                _validate_source_entries(
                    body.get("retrieved_references"),
                    "retrieved_references",
                    "retrieved reference",
                )
                _validate_source_entries(
                    body.get("context_citations"),
                    "context_citations",
                    "context citation",
                )
                _validate_source_entries(
                    body.get("source_citations"),
                    "source_citations",
                    "source citation",
                )
                _validate_source_entries(
                    body.get("evidence_citations"),
                    "evidence_citations",
                    "evidence citation",
                )
                _validate_source_entries(
                    body.get("retrieval_references"),
                    "retrieval_references",
                    "retrieval reference",
                )
                _validate_source_entries(
                    body.get("supporting_citations"),
                    "supporting_citations",
                    "supporting citation",
                )
                _validate_source_entries(
                    body.get("retrieved_citations"),
                    "retrieved_citations",
                    "retrieved citation",
                )
                _validate_source_entries(
                    body.get("retrieval_citations"),
                    "retrieval_citations",
                    "retrieval citation",
                )
                _validate_source_entries(
                    body.get("retrieval_sources"),
                    "retrieval_sources",
                    "retrieval source",
                )
                _validate_source_entries(
                    body.get("retrieval_documents"),
                    "retrieval_documents",
                    "retrieval document",
                )
                _validate_source_entries(
                    body.get("retrieval_passages"),
                    "retrieval_passages",
                    "retrieval passage",
                )
                _validate_source_entries(
                    body.get("retrieval_chunks"),
                    "retrieval_chunks",
                    "retrieval chunk",
                )
                _validate_source_entries(
                    body.get("retrieval_evidence"),
                    "retrieval_evidence",
                    "retrieval evidence",
                )
                _validate_source_entries(
                    body.get("retrieval_context"),
                    "retrieval_context",
                    "retrieval context",
                )
                _validate_source_entries(
                    body.get("retrieval_annotations"),
                    "retrieval_annotations",
                    "retrieval annotation",
                )
                _validate_source_entries(
                    body.get("context_results"),
                    "context_results",
                    "context result",
                )
                _validate_source_entries(
                    body.get("context_annotations"),
                    "context_annotations",
                    "context annotation",
                )
                _validate_source_entries(
                    body.get("source_results"),
                    "source_results",
                    "source result",
                )
                _validate_source_entries(
                    body.get("source_annotations"),
                    "source_annotations",
                    "source annotation",
                )
                _validate_source_entries(
                    body.get("retrieved_results"),
                    "retrieved_results",
                    "retrieved result",
                )
                _validate_source_entries(
                    body.get("retrieved_annotations"),
                    "retrieved_annotations",
                    "retrieved annotation",
                )
                _validate_source_entries(
                    body.get("supporting_results"),
                    "supporting_results",
                    "supporting result",
                )
                _validate_source_entries(
                    body.get("supporting_annotations"),
                    "supporting_annotations",
                    "supporting annotation",
                )
                _validate_source_entries(
                    body.get("evidence_results"),
                    "evidence_results",
                    "evidence result",
                )
                _validate_source_entries(
                    body.get("evidence_annotations"),
                    "evidence_annotations",
                    "evidence annotation",
                )
                _validate_source_entries(
                    body.get("grounding_results"),
                    "grounding_results",
                    "grounding result",
                )
                _validate_source_entries(
                    body.get("grounding_annotations"),
                    "grounding_annotations",
                    "grounding annotation",
                )
                _validate_source_entries(
                    body.get("citation_results"),
                    "citation_results",
                    "citation result",
                )
                _validate_source_entries(
                    body.get("citation_annotations"),
                    "citation_annotations",
                    "citation annotation",
                )
                _validate_source_entries(
                    body.get("citation_sources"),
                    "citation_sources",
                    "citation source",
                )
                _validate_source_entries(
                    body.get("citation_documents"),
                    "citation_documents",
                    "citation document",
                )
                _validate_source_entries(
                    body.get("citation_references"),
                    "citation_references",
                    "citation reference",
                )
                _validate_source_entries(
                    body.get("citation_passages"),
                    "citation_passages",
                    "citation passage",
                )
                _validate_source_entries(
                    body.get("citation_chunks"),
                    "citation_chunks",
                    "citation chunk",
                )
                _validate_source_entries(
                    body.get("citation_evidence"),
                    "citation_evidence",
                    "citation evidence",
                )
                _validate_source_entries(
                    body.get("citation_context"),
                    "citation_context",
                    "citation context",
                )
                _validate_source_entries(
                    body.get("grounding_sources"),
                    "grounding_sources",
                    "grounding source",
                )
                _validate_source_entries(
                    body.get("grounding_documents"),
                    "grounding_documents",
                    "grounding document",
                )
                _validate_source_entries(
                    body.get("grounding_context"),
                    "grounding_context",
                    "grounding context",
                )
                _validate_source_entries(
                    body.get("grounding_evidence"),
                    "grounding_evidence",
                    "grounding evidence",
                )
                _validate_source_entries(
                    body.get("grounding_references"),
                    "grounding_references",
                    "grounding reference",
                )
                _validate_source_entries(
                    body.get("grounding_passages"),
                    "grounding_passages",
                    "grounding passage",
                )
                _validate_source_entries(
                    body.get("grounding_chunks"),
                    "grounding_chunks",
                    "grounding chunk",
                )
                _validate_source_entries(
                    body.get("grounding_citations"),
                    "grounding_citations",
                    "grounding citation",
                )
                _validate_source_entries(
                    body.get("supporting_context"),
                    "supporting_context",
                    "supporting context",
                )
                _validate_source_entries(
                    body.get("evidence_context"),
                    "evidence_context",
                    "evidence context",
                )
                _validate_source_entries(
                    body.get("source_context"),
                    "source_context",
                    "source context",
                )
                _validate_source_entries(
                    body.get("search_context"),
                    "search_context",
                    "search context",
                )
                _validate_source_entries(
                    body.get("web_search_context"),
                    "web_search_context",
                    "web search context",
                )
                _validate_source_entries(
                    body.get("search_sources"),
                    "search_sources",
                    "search source",
                )
                _validate_source_entries(
                    body.get("search_documents"),
                    "search_documents",
                    "search document",
                )
                _validate_source_entries(
                    body.get("search_evidence"),
                    "search_evidence",
                    "search evidence",
                )
                _validate_source_entries(
                    body.get("search_references"),
                    "search_references",
                    "search reference",
                )
                _validate_source_entries(
                    body.get("search_citations"),
                    "search_citations",
                    "search citation",
                )
                _validate_source_entries(
                    body.get("search_chunks"),
                    "search_chunks",
                    "search chunk",
                )
                _validate_search_entry_point(
                    body.get("search_entry_point")
                )
                _validate_source_entries(
                    body.get("search_passages"),
                    "search_passages",
                    "search passage",
                )
                _validate_source_entries(
                    body.get("search_annotations"),
                    "search_annotations",
                    "search annotation",
                )
                _validate_source_entries(
                    body.get("search_queries"),
                    "search_queries",
                    "search query",
                )
                _validate_source_entries(
                    body.get("web_search_queries"),
                    "web_search_queries",
                    "web search query",
                )
                _validate_source_entries(
                    body.get("search_snippets"),
                    "search_snippets",
                    "search snippet",
                )
                _validate_source_entries(
                    body.get("search_highlights"),
                    "search_highlights",
                    "search highlight",
                )
                _validate_source_entries(
                    body.get("search_links"),
                    "search_links",
                    "search link",
                )
                _validate_source_entries(
                    body.get("search_answers"),
                    "search_answers",
                    "search answer",
                )
                _validate_source_entries(
                    body.get("search_summary"),
                    "search_summary",
                    "search summary",
                )
                _validate_source_entries(
                    body.get("search_excerpts"),
                    "search_excerpts",
                    "search excerpt",
                )
                _validate_source_entries(
                    body.get("search_findings"),
                    "search_findings",
                    "search finding",
                )
                _validate_source_entries(
                    body.get("search_quotes"),
                    "search_quotes",
                    "search quote",
                )
                _validate_source_entries(
                    body.get("search_facts"),
                    "search_facts",
                    "search fact",
                )
                _validate_source_entries(
                    body.get("search_claims"),
                    "search_claims",
                    "search claim",
                )
                _validate_source_entries(
                    body.get("search_overview"),
                    "search_overview",
                    "search overview",
                )
                _validate_source_entries(
                    body.get("search_notes"),
                    "search_notes",
                    "search note",
                )
                _validate_source_entries(
                    body.get("search_insights"),
                    "search_insights",
                    "search insight",
                )
                _validate_source_entries(
                    body.get("search_records"),
                    "search_records",
                    "search record",
                )
                _validate_source_entries(
                    body.get("search_items"),
                    "search_items",
                    "search item",
                )
                _validate_source_entries(
                    body.get("search_hits"),
                    "search_hits",
                    "search hit",
                )
                _validate_source_entries(
                    body.get("search_data"),
                    "search_data",
                    "search datum",
                )
                _validate_source_entries(
                    body.get("search_details"),
                    "search_details",
                    "search detail",
                )
                _validate_source_entries(
                    body.get("search_matches"),
                    "search_matches",
                    "search match",
                )
                _validate_source_entries(
                    body.get("search_entries"),
                    "search_entries",
                    "search entry",
                )
                _validate_source_entries(
                    body.get("search_extracts"),
                    "search_extracts",
                    "search extract",
                )
                _validate_source_entries(
                    body.get("search_proofs"),
                    "search_proofs",
                    "search proof",
                )
                _validate_source_entries(
                    body.get("grounding_extracts"),
                    "grounding_extracts",
                    "grounding extract",
                )
                _validate_source_entries(
                    body.get("grounding_proofs"),
                    "grounding_proofs",
                    "grounding proof",
                )
                _validate_source_entries(
                    body.get("citation_extracts"),
                    "citation_extracts",
                    "citation extract",
                )
                _validate_source_entries(
                    body.get("citation_proofs"),
                    "citation_proofs",
                    "citation proof",
                )
                _validate_source_entries(
                    body.get("source_extracts"),
                    "source_extracts",
                    "source extract",
                )
                _validate_source_entries(
                    body.get("source_proofs"),
                    "source_proofs",
                    "source proof",
                )
                _validate_source_entries(
                    body.get("evidence_extracts"),
                    "evidence_extracts",
                    "evidence extract",
                )
                _validate_source_entries(
                    body.get("evidence_proofs"),
                    "evidence_proofs",
                    "evidence proof",
                )
                _validate_source_entries(
                    body.get("reference_extracts"),
                    "reference_extracts",
                    "reference extract",
                )
                _validate_source_entries(
                    body.get("reference_proofs"),
                    "reference_proofs",
                    "reference proof",
                )
                _validate_source_entries(
                    body.get("retrieval_extracts"),
                    "retrieval_extracts",
                    "retrieval extract",
                )
                _validate_source_entries(
                    body.get("retrieval_proofs"),
                    "retrieval_proofs",
                    "retrieval proof",
                )
                _validate_source_entries(
                    body.get("context_extracts"),
                    "context_extracts",
                    "context extract",
                )
                _validate_source_entries(
                    body.get("context_proofs"),
                    "context_proofs",
                    "context proof",
                )
                _validate_source_entries(
                    body.get("supporting_extracts"),
                    "supporting_extracts",
                    "supporting extract",
                )
                _validate_source_entries(
                    body.get("supporting_proofs"),
                    "supporting_proofs",
                    "supporting proof",
                )
                _validate_source_entries(
                    body.get("grounding_data"),
                    "grounding_data",
                    "grounding data",
                )
                _validate_source_entries(
                    body.get("grounding_details"),
                    "grounding_details",
                    "grounding detail",
                )
                _validate_source_entries(
                    body.get("citation_matches"),
                    "citation_matches",
                    "citation match",
                )
                _validate_source_entries(
                    body.get("citation_entries"),
                    "citation_entries",
                    "citation entry",
                )
                _validate_source_entries(
                    body.get("grounding_matches"),
                    "grounding_matches",
                    "grounding match",
                )
                _validate_source_entries(
                    body.get("grounding_entries"),
                    "grounding_entries",
                    "grounding entry",
                )
                _validate_source_entries(
                    body.get("grounding_snippets"),
                    "grounding_snippets",
                    "grounding snippet",
                )
                _validate_source_entries(
                    body.get("grounding_excerpts"),
                    "grounding_excerpts",
                    "grounding excerpt",
                )
                _validate_source_entries(
                    body.get("citation_data"),
                    "citation_data",
                    "citation data",
                )
                _validate_source_entries(
                    body.get("citation_details"),
                    "citation_details",
                    "citation detail",
                )
                _validate_source_entries(
                    body.get("citation_snippets"),
                    "citation_snippets",
                    "citation snippet",
                )
                _validate_source_entries(
                    body.get("citation_excerpts"),
                    "citation_excerpts",
                    "citation excerpt",
                )
                _validate_source_entries(
                    body.get("grounding_items"),
                    "grounding_items",
                    "grounding item",
                )
                _validate_source_entries(
                    body.get("grounding_records"),
                    "grounding_records",
                    "grounding record",
                )
                _validate_source_entries(
                    body.get("citation_items"),
                    "citation_items",
                    "citation item",
                )
                _validate_source_entries(
                    body.get("citation_records"),
                    "citation_records",
                    "citation record",
                )
                _validate_source_entries(
                    body.get("evidence_items"),
                    "evidence_items",
                    "evidence item",
                )
                _validate_source_entries(
                    body.get("evidence_records"),
                    "evidence_records",
                    "evidence record",
                )
                _validate_source_entries(
                    body.get("source_items"),
                    "source_items",
                    "source item",
                )
                _validate_source_entries(
                    body.get("source_records"),
                    "source_records",
                    "source record",
                )
                _validate_source_entries(
                    body.get("reference_items"),
                    "reference_items",
                    "reference item",
                )
                _validate_source_entries(
                    body.get("reference_records"),
                    "reference_records",
                    "reference record",
                )
                _validate_source_entries(
                    body.get("supporting_items"),
                    "supporting_items",
                    "supporting item",
                )
                _validate_source_entries(
                    body.get("supporting_records"),
                    "supporting_records",
                    "supporting record",
                )
                _validate_source_entries(
                    body.get("reference_data"),
                    "reference_data",
                    "reference data",
                )
                _validate_source_entries(
                    body.get("reference_details"),
                    "reference_details",
                    "reference detail",
                )
                _validate_source_entries(
                    body.get("reference_snippets"),
                    "reference_snippets",
                    "reference snippet",
                )
                _validate_source_entries(
                    body.get("reference_excerpts"),
                    "reference_excerpts",
                    "reference excerpt",
                )
                _validate_source_entries(
                    body.get("supporting_data"),
                    "supporting_data",
                    "supporting data",
                )
                _validate_source_entries(
                    body.get("supporting_details"),
                    "supporting_details",
                    "supporting detail",
                )
                _validate_source_entries(
                    body.get("supporting_snippets"),
                    "supporting_snippets",
                    "supporting snippet",
                )
                _validate_source_entries(
                    body.get("supporting_excerpts"),
                    "supporting_excerpts",
                    "supporting excerpt",
                )
                _validate_source_entries(
                    body.get("evidence_data"),
                    "evidence_data",
                    "evidence data",
                )
                _validate_source_entries(
                    body.get("evidence_details"),
                    "evidence_details",
                    "evidence detail",
                )
                _validate_source_entries(
                    body.get("evidence_snippets"),
                    "evidence_snippets",
                    "evidence snippet",
                )
                _validate_source_entries(
                    body.get("evidence_excerpts"),
                    "evidence_excerpts",
                    "evidence excerpt",
                )
                _validate_source_entries(
                    body.get("source_data"),
                    "source_data",
                    "source data",
                )
                _validate_source_entries(
                    body.get("source_details"),
                    "source_details",
                    "source detail",
                )
                _validate_source_entries(
                    body.get("source_snippets"),
                    "source_snippets",
                    "source snippet",
                )
                _validate_source_entries(
                    body.get("source_excerpts"),
                    "source_excerpts",
                    "source excerpt",
                )
                _validate_source_entries(
                    body.get("backing_items"),
                    "backing_items",
                    "backing item",
                )
                _validate_source_entries(
                    body.get("backing_records"),
                    "backing_records",
                    "backing record",
                )
                _validate_source_entries(
                    body.get("backing_data"),
                    "backing_data",
                    "backing data",
                )
                _validate_source_entries(
                    body.get("backing_details"),
                    "backing_details",
                    "backing detail",
                )
                _validate_source_entries(
                    body.get("backing_snippets"),
                    "backing_snippets",
                    "backing snippet",
                )
                _validate_source_entries(
                    body.get("backing_excerpts"),
                    "backing_excerpts",
                    "backing excerpt",
                )
                _validate_source_entries(
                    body.get("proof_items"),
                    "proof_items",
                    "proof item",
                )
                _validate_source_entries(
                    body.get("proof_records"),
                    "proof_records",
                    "proof record",
                )
                _validate_source_entries(
                    body.get("proof_data"),
                    "proof_data",
                    "proof data",
                )
                _validate_source_entries(
                    body.get("proof_details"),
                    "proof_details",
                    "proof detail",
                )
                _validate_source_entries(
                    body.get("proof_snippets"),
                    "proof_snippets",
                    "proof snippet",
                )
                _validate_source_entries(
                    body.get("proof_excerpts"),
                    "proof_excerpts",
                    "proof excerpt",
                )
                _validate_source_entries(
                    body.get("document_items"),
                    "document_items",
                    "document item",
                )
                _validate_source_entries(
                    body.get("document_records"),
                    "document_records",
                    "document record",
                )
                _validate_source_entries(
                    body.get("document_data"),
                    "document_data",
                    "document data",
                )
                _validate_source_entries(
                    body.get("document_details"),
                    "document_details",
                    "document detail",
                )
                _validate_source_entries(
                    body.get("document_snippets"),
                    "document_snippets",
                    "document snippet",
                )
                _validate_source_entries(
                    body.get("document_excerpts"),
                    "document_excerpts",
                    "document excerpt",
                )
                _validate_source_entries(
                    body.get("attachment_items"),
                    "attachment_items",
                    "attachment item",
                )
                _validate_source_entries(
                    body.get("attachment_records"),
                    "attachment_records",
                    "attachment record",
                )
                _validate_source_entries(
                    body.get("attachment_data"),
                    "attachment_data",
                    "attachment data",
                )
                _validate_source_entries(
                    body.get("attachment_details"),
                    "attachment_details",
                    "attachment detail",
                )
                _validate_source_entries(
                    body.get("attachment_snippets"),
                    "attachment_snippets",
                    "attachment snippet",
                )
                _validate_source_entries(
                    body.get("attachment_excerpts"),
                    "attachment_excerpts",
                    "attachment excerpt",
                )
                _validate_source_entries(
                    body.get("file_items"),
                    "file_items",
                    "file item",
                )
                _validate_source_entries(
                    body.get("file_records"),
                    "file_records",
                    "file record",
                )
                _validate_source_entries(
                    body.get("file_details"),
                    "file_details",
                    "file detail",
                )
                _validate_source_entries(
                    body.get("file_snippets"),
                    "file_snippets",
                    "file snippet",
                )
                _validate_source_entries(
                    body.get("file_data"),
                    "file_data",
                    "file data",
                )
                _validate_source_entries(
                    body.get("file_excerpts"),
                    "file_excerpts",
                    "file excerpt",
                )
                _validate_source_entries(
                    body.get("media_items"),
                    "media_items",
                    "media item",
                )
                _validate_source_entries(
                    body.get("media_records"),
                    "media_records",
                    "media record",
                )
                _validate_source_entries(
                    body.get("media_data"),
                    "media_data",
                    "media data",
                )
                _validate_source_entries(
                    body.get("media_details"),
                    "media_details",
                    "media detail",
                )
                _validate_source_entries(
                    body.get("media_snippets"),
                    "media_snippets",
                    "media snippet",
                )
                _validate_source_entries(
                    body.get("media_excerpts"),
                    "media_excerpts",
                    "media excerpt",
                )
                _validate_source_entries(
                    body.get("upload_items"),
                    "upload_items",
                    "upload item",
                )
                _validate_source_entries(
                    body.get("upload_records"),
                    "upload_records",
                    "upload record",
                )
                _validate_source_entries(
                    body.get("upload_data"),
                    "upload_data",
                    "upload data",
                )
                _validate_source_entries(
                    body.get("upload_details"),
                    "upload_details",
                    "upload detail",
                )
                _validate_source_entries(
                    body.get("upload_snippets"),
                    "upload_snippets",
                    "upload snippet",
                )
                _validate_source_entries(
                    body.get("upload_excerpts"),
                    "upload_excerpts",
                    "upload excerpt",
                )
                _validate_source_entries(
                    body.get("image_items"),
                    "image_items",
                    "image item",
                )
                _validate_source_entries(
                    body.get("image_records"),
                    "image_records",
                    "image record",
                )
                _validate_source_entries(
                    body.get("image_data"),
                    "image_data",
                    "image data",
                )
                _validate_source_entries(
                    body.get("image_details"),
                    "image_details",
                    "image detail",
                )
                _validate_source_entries(
                    body.get("image_snippets"),
                    "image_snippets",
                    "image snippet",
                )
                _validate_source_entries(
                    body.get("image_excerpts"),
                    "image_excerpts",
                    "image excerpt",
                )
                _validate_source_entries(
                    body.get("audio_items"),
                    "audio_items",
                    "audio item",
                )
                _validate_source_entries(
                    body.get("audio_records"),
                    "audio_records",
                    "audio record",
                )
                _validate_source_entries(
                    body.get("audio_data"),
                    "audio_data",
                    "audio data",
                )
                _validate_source_entries(
                    body.get("audio_details"),
                    "audio_details",
                    "audio detail",
                )
                _validate_source_entries(
                    body.get("audio_snippets"),
                    "audio_snippets",
                    "audio snippet",
                )
                _validate_source_entries(
                    body.get("audio_excerpts"),
                    "audio_excerpts",
                    "audio excerpt",
                )
                _validate_source_entries(
                    body.get("video_items"),
                    "video_items",
                    "video item",
                )
                _validate_source_entries(
                    body.get("video_records"),
                    "video_records",
                    "video record",
                )
                _validate_source_entries(
                    body.get("video_data"),
                    "video_data",
                    "video data",
                )
                _validate_source_entries(
                    body.get("video_details"),
                    "video_details",
                    "video detail",
                )
                _validate_source_entries(
                    body.get("video_snippets"),
                    "video_snippets",
                    "video snippet",
                )
                _validate_source_entries(
                    body.get("video_excerpts"),
                    "video_excerpts",
                    "video excerpt",
                )
                _validate_source_entries(
                    body.get("spreadsheet_items"),
                    "spreadsheet_items",
                    "spreadsheet item",
                )
                _validate_source_entries(
                    body.get("spreadsheet_records"),
                    "spreadsheet_records",
                    "spreadsheet record",
                )
                _validate_source_entries(
                    body.get("spreadsheet_data"),
                    "spreadsheet_data",
                    "spreadsheet data",
                )
                _validate_source_entries(
                    body.get("spreadsheet_details"),
                    "spreadsheet_details",
                    "spreadsheet detail",
                )
                _validate_source_entries(
                    body.get("spreadsheet_snippets"),
                    "spreadsheet_snippets",
                    "spreadsheet snippet",
                )
                _validate_source_entries(
                    body.get("spreadsheet_excerpts"),
                    "spreadsheet_excerpts",
                    "spreadsheet excerpt",
                )
                _validate_source_entries(
                    body.get("presentation_items"),
                    "presentation_items",
                    "presentation item",
                )
                _validate_source_entries(
                    body.get("presentation_records"),
                    "presentation_records",
                    "presentation record",
                )
                _validate_source_entries(
                    body.get("presentation_data"),
                    "presentation_data",
                    "presentation data",
                )
                _validate_source_entries(
                    body.get("presentation_details"),
                    "presentation_details",
                    "presentation detail",
                )
                _validate_source_entries(
                    body.get("presentation_snippets"),
                    "presentation_snippets",
                    "presentation snippet",
                )
                _validate_source_entries(
                    body.get("presentation_excerpts"),
                    "presentation_excerpts",
                    "presentation excerpt",
                )
                _validate_source_entries(
                    body.get("note_items"),
                    "note_items",
                    "note item",
                )
                _validate_source_entries(
                    body.get("note_records"),
                    "note_records",
                    "note record",
                )
                _validate_source_entries(
                    body.get("note_data"),
                    "note_data",
                    "note data",
                )
                _validate_source_entries(
                    body.get("note_details"),
                    "note_details",
                    "note detail",
                )
                _validate_source_entries(
                    body.get("note_snippets"),
                    "note_snippets",
                    "note snippet",
                )
                _validate_source_entries(
                    body.get("note_excerpts"),
                    "note_excerpts",
                    "note excerpt",
                )
                _validate_source_entries(
                    body.get("memo_items"),
                    "memo_items",
                    "memo item",
                )
                _validate_source_entries(
                    body.get("memo_records"),
                    "memo_records",
                    "memo record",
                )
                _validate_source_entries(
                    body.get("memo_data"),
                    "memo_data",
                    "memo data",
                )
                _validate_source_entries(
                    body.get("memo_details"),
                    "memo_details",
                    "memo detail",
                )
                _validate_source_entries(
                    body.get("memo_snippets"),
                    "memo_snippets",
                    "memo snippet",
                )
                _validate_source_entries(
                    body.get("memo_excerpts"),
                    "memo_excerpts",
                    "memo excerpt",
                )
                _validate_source_entries(
                    body.get("journal_items"),
                    "journal_items",
                    "journal item",
                )
                _validate_source_entries(
                    body.get("journal_records"),
                    "journal_records",
                    "journal record",
                )
                _validate_source_entries(
                    body.get("journal_data"),
                    "journal_data",
                    "journal data",
                )
                _validate_source_entries(
                    body.get("journal_details"),
                    "journal_details",
                    "journal detail",
                )
                _validate_source_entries(
                    body.get("journal_snippets"),
                    "journal_snippets",
                    "journal snippet",
                )
                _validate_source_entries(
                    body.get("journal_excerpts"),
                    "journal_excerpts",
                    "journal excerpt",
                )
                _validate_source_entries(
                    body.get("diary_items"),
                    "diary_items",
                    "diary item",
                )
                _validate_source_entries(
                    body.get("diary_records"),
                    "diary_records",
                    "diary record",
                )
                _validate_source_entries(
                    body.get("diary_data"),
                    "diary_data",
                    "diary data",
                )
                _validate_source_entries(
                    body.get("diary_details"),
                    "diary_details",
                    "diary detail",
                )
                _validate_source_entries(
                    body.get("diary_snippets"),
                    "diary_snippets",
                    "diary snippet",
                )
                _validate_source_entries(
                    body.get("diary_excerpts"),
                    "diary_excerpts",
                    "diary excerpt",
                )
                _validate_source_entries(
                    body.get("log_items"),
                    "log_items",
                    "log item",
                )
                _validate_source_entries(
                    body.get("log_records"),
                    "log_records",
                    "log record",
                )
                _validate_source_entries(
                    body.get("log_data"),
                    "log_data",
                    "log data",
                )
                _validate_source_entries(
                    body.get("log_details"),
                    "log_details",
                    "log detail",
                )
                _validate_source_entries(
                    body.get("log_snippets"),
                    "log_snippets",
                    "log snippet",
                )
                _validate_source_entries(
                    body.get("log_excerpts"),
                    "log_excerpts",
                    "log excerpt",
                )
                _validate_source_entries(
                    body.get("record_items"),
                    "record_items",
                    "record item",
                )
                _validate_source_entries(
                    body.get("record_records"),
                    "record_records",
                    "record record",
                )
                _validate_source_entries(
                    body.get("record_data"),
                    "record_data",
                    "record data",
                )
                _validate_source_entries(
                    body.get("record_details"),
                    "record_details",
                    "record detail",
                )
                _validate_source_entries(
                    body.get("record_snippets"),
                    "record_snippets",
                    "record snippet",
                )
                _validate_source_entries(
                    body.get("record_excerpts"),
                    "record_excerpts",
                    "record excerpt",
                )
                _validate_source_entries(
                    body.get("archive_items"),
                    "archive_items",
                    "archive item",
                )
                _validate_source_entries(
                    body.get("archive_records"),
                    "archive_records",
                    "archive record",
                )
                _validate_source_entries(
                    body.get("archive_data"),
                    "archive_data",
                    "archive data",
                )
                _validate_source_entries(
                    body.get("archive_details"),
                    "archive_details",
                    "archive detail",
                )
                _validate_source_entries(
                    body.get("archive_snippets"),
                    "archive_snippets",
                    "archive snippet",
                )
                _validate_source_entries(
                    body.get("archive_excerpts"),
                    "archive_excerpts",
                    "archive excerpt",
                )
                _validate_source_entries(
                    body.get("vault_items"),
                    "vault_items",
                    "vault item",
                )
                _validate_source_entries(
                    body.get("vault_records"),
                    "vault_records",
                    "vault record",
                )
                _validate_source_entries(
                    body.get("vault_data"),
                    "vault_data",
                    "vault data",
                )
                _validate_source_entries(
                    body.get("vault_details"),
                    "vault_details",
                    "vault detail",
                )
                _validate_source_entries(
                    body.get("vault_snippets"),
                    "vault_snippets",
                    "vault snippet",
                )
                _validate_source_entries(
                    body.get("vault_excerpts"),
                    "vault_excerpts",
                    "vault excerpt",
                )
                _validate_source_entries(
                    body.get("store_items"),
                    "store_items",
                    "store item",
                )
                _validate_source_entries(
                    body.get("store_records"),
                    "store_records",
                    "store record",
                )
                _validate_source_entries(
                    body.get("store_data"),
                    "store_data",
                    "store data",
                )
                _validate_source_entries(
                    body.get("store_details"),
                    "store_details",
                    "store detail",
                )
                _validate_source_entries(
                    body.get("store_snippets"),
                    "store_snippets",
                    "store snippet",
                )
                _validate_source_entries(
                    body.get("store_excerpts"),
                    "store_excerpts",
                    "store excerpt",
                )
                _validate_source_entries(
                    body.get("storage_items"),
                    "storage_items",
                    "storage item",
                )
                _validate_source_entries(
                    body.get("storage_records"),
                    "storage_records",
                    "storage record",
                )
                _validate_source_entries(
                    body.get("storage_data"),
                    "storage_data",
                    "storage data",
                )
                _validate_source_entries(
                    body.get("storage_details"),
                    "storage_details",
                    "storage detail",
                )
                _validate_source_entries(
                    body.get("storage_snippets"),
                    "storage_snippets",
                    "storage snippet",
                )
                _validate_source_entries(
                    body.get("storage_excerpts"),
                    "storage_excerpts",
                    "storage excerpt",
                )
                _validate_source_entries(
                    body.get("backup_data"),
                    "backup_data",
                    "backup data",
                )
                _validate_source_entries(
                    body.get("backup_details"),
                    "backup_details",
                    "backup detail",
                )
                _validate_source_entries(
                    body.get("backup_snippets"),
                    "backup_snippets",
                    "backup snippet",
                )
                _validate_source_entries(
                    body.get("backup_excerpts"),
                    "backup_excerpts",
                    "backup excerpt",
                )
                _validate_source_entries(
                    body.get("backup_items"),
                    "backup_items",
                    "backup item",
                )
                _validate_source_entries(
                    body.get("backup_records"),
                    "backup_records",
                    "backup record",
                )
                _validate_source_entries(
                    body.get("snapshot_items"),
                    "snapshot_items",
                    "snapshot item",
                )
                _validate_source_entries(
                    body.get("snapshot_records"),
                    "snapshot_records",
                    "snapshot record",
                )
                _validate_source_entries(
                    body.get("snapshot_data"),
                    "snapshot_data",
                    "snapshot data",
                )
                _validate_source_entries(
                    body.get("snapshot_details"),
                    "snapshot_details",
                    "snapshot detail",
                )
                _validate_source_entries(
                    body.get("snapshot_snippets"),
                    "snapshot_snippets",
                    "snapshot snippet",
                )
                _validate_source_entries(
                    body.get("snapshot_excerpts"),
                    "snapshot_excerpts",
                    "snapshot excerpt",
                )
                _validate_source_entries(
                    body.get("restore_items"),
                    "restore_items",
                    "restore item",
                )
                _validate_source_entries(
                    body.get("restore_records"),
                    "restore_records",
                    "restore record",
                )
                _validate_source_entries(
                    body.get("restore_data"),
                    "restore_data",
                    "restore data",
                )
                _validate_source_entries(
                    body.get("restore_details"),
                    "restore_details",
                    "restore detail",
                )
                _validate_source_entries(
                    body.get("restore_snippets"),
                    "restore_snippets",
                    "restore snippet",
                )
                _validate_source_entries(
                    body.get("restore_excerpts"),
                    "restore_excerpts",
                    "restore excerpt",
                )
                _validate_source_entries(
                    body.get("mirror_items"),
                    "mirror_items",
                    "mirror item",
                )
                _validate_source_entries(
                    body.get("mirror_records"),
                    "mirror_records",
                    "mirror record",
                )
                _validate_source_entries(
                    body.get("mirror_data"),
                    "mirror_data",
                    "mirror data",
                )
                _validate_source_entries(
                    body.get("mirror_details"),
                    "mirror_details",
                    "mirror detail",
                )
                _validate_source_entries(
                    body.get("mirror_snippets"),
                    "mirror_snippets",
                    "mirror snippet",
                )
                _validate_source_entries(
                    body.get("mirror_excerpts"),
                    "mirror_excerpts",
                    "mirror excerpt",
                )
                _validate_source_entries(
                    body.get("replica_items"),
                    "replica_items",
                    "replica item",
                )
                _validate_source_entries(
                    body.get("replica_records"),
                    "replica_records",
                    "replica record",
                )
                _validate_source_entries(
                    body.get("replica_data"),
                    "replica_data",
                    "replica data",
                )
                _validate_source_entries(
                    body.get("replica_details"),
                    "replica_details",
                    "replica detail",
                )
                _validate_source_entries(
                    body.get("replica_snippets"),
                    "replica_snippets",
                    "replica snippet",
                )
                _validate_source_entries(
                    body.get("replica_excerpts"),
                    "replica_excerpts",
                    "replica excerpt",
                )
                _validate_source_entries(
                    body.get("duplicate_items"),
                    "duplicate_items",
                    "duplicate item",
                )
                _validate_source_entries(
                    body.get("duplicate_records"),
                    "duplicate_records",
                    "duplicate record",
                )
                _validate_source_entries(
                    body.get("duplicate_data"),
                    "duplicate_data",
                    "duplicate data",
                )
                _validate_source_entries(
                    body.get("duplicate_details"),
                    "duplicate_details",
                    "duplicate detail",
                )
                _validate_source_entries(
                    body.get("duplicate_snippets"),
                    "duplicate_snippets",
                    "duplicate snippet",
                )
                _validate_source_entries(
                    body.get("duplicate_excerpts"),
                    "duplicate_excerpts",
                    "duplicate excerpt",
                )
                _validate_source_entries(
                    body.get("echo_items"),
                    "echo_items",
                    "echo item",
                )
                _validate_source_entries(
                    body.get("echo_records"),
                    "echo_records",
                    "echo record",
                )
                _validate_source_entries(
                    body.get("echo_data"),
                    "echo_data",
                    "echo data",
                )
                _validate_source_entries(
                    body.get("echo_details"),
                    "echo_details",
                    "echo detail",
                )
                _validate_source_entries(
                    body.get("echo_snippets"),
                    "echo_snippets",
                    "echo snippet",
                )
                _validate_source_entries(
                    body.get("echo_excerpts"),
                    "echo_excerpts",
                    "echo excerpt",
                )
                _validate_source_entries(
                    body.get("fallback_items"),
                    "fallback_items",
                    "fallback item",
                )
                _validate_source_entries(
                    body.get("fallback_records"),
                    "fallback_records",
                    "fallback record",
                )
                _validate_source_entries(
                    body.get("fallback_data"),
                    "fallback_data",
                    "fallback data",
                )
                _validate_source_entries(
                    body.get("fallback_details"),
                    "fallback_details",
                    "fallback detail",
                )
                _validate_source_entries(
                    body.get("fallback_snippets"),
                    "fallback_snippets",
                    "fallback snippet",
                )
                _validate_source_entries(
                    body.get("fallback_excerpts"),
                    "fallback_excerpts",
                    "fallback excerpt",
                )
                _validate_source_entries(
                    body.get("reserve_items"),
                    "reserve_items",
                    "reserve item",
                )
                _validate_source_entries(
                    body.get("reserve_records"),
                    "reserve_records",
                    "reserve record",
                )
                _validate_source_entries(
                    body.get("reserve_data"),
                    "reserve_data",
                    "reserve data",
                )
                _validate_source_entries(
                    body.get("reserve_details"),
                    "reserve_details",
                    "reserve detail",
                )
                _validate_source_entries(
                    body.get("reserve_snippets"),
                    "reserve_snippets",
                    "reserve snippet",
                )
                _validate_source_entries(
                    body.get("reserve_excerpts"),
                    "reserve_excerpts",
                    "reserve excerpt",
                )
                _validate_source_entries(
                    body.get("standby_items"),
                    "standby_items",
                    "standby item",
                )
                _validate_source_entries(
                    body.get("standby_records"),
                    "standby_records",
                    "standby record",
                )
                _validate_source_entries(
                    body.get("standby_data"),
                    "standby_data",
                    "standby data",
                )
                _validate_source_entries(
                    body.get("standby_details"),
                    "standby_details",
                    "standby detail",
                )
                _validate_source_entries(
                    body.get("standby_snippets"),
                    "standby_snippets",
                    "standby snippet",
                )
                _validate_source_entries(
                    body.get("standby_excerpts"),
                    "standby_excerpts",
                    "standby excerpt",
                )
                _validate_source_entries(
                    body.get("spare_items"),
                    "spare_items",
                    "spare item",
                )
                _validate_source_entries(
                    body.get("spare_records"),
                    "spare_records",
                    "spare record",
                )
                _validate_source_entries(
                    body.get("spare_data"),
                    "spare_data",
                    "spare data",
                )
                _validate_source_entries(
                    body.get("spare_details"),
                    "spare_details",
                    "spare detail",
                )
                _validate_source_entries(
                    body.get("spare_snippets"),
                    "spare_snippets",
                    "spare snippet",
                )
                _validate_source_entries(
                    body.get("spare_excerpts"),
                    "spare_excerpts",
                    "spare excerpt",
                )
                _validate_source_entries(
                    body.get("auxiliary_items"),
                    "auxiliary_items",
                    "auxiliary item",
                )
                _validate_source_entries(
                    body.get("auxiliary_records"),
                    "auxiliary_records",
                    "auxiliary record",
                )
                _validate_source_entries(
                    body.get("auxiliary_data"),
                    "auxiliary_data",
                    "auxiliary data",
                )
                _validate_source_entries(
                    body.get("auxiliary_details"),
                    "auxiliary_details",
                    "auxiliary detail",
                )
                _validate_source_entries(
                    body.get("auxiliary_snippets"),
                    "auxiliary_snippets",
                    "auxiliary snippet",
                )
                _validate_source_entries(
                    body.get("auxiliary_excerpts"),
                    "auxiliary_excerpts",
                    "auxiliary excerpt",
                )
                _validate_source_entries(
                    body.get("supplementary_items"),
                    "supplementary_items",
                    "supplementary item",
                )
                _validate_source_entries(
                    body.get("supplementary_records"),
                    "supplementary_records",
                    "supplementary record",
                )
                _validate_source_entries(
                    body.get("supplementary_data"),
                    "supplementary_data",
                    "supplementary data",
                )
                _validate_source_entries(
                    body.get("supplementary_details"),
                    "supplementary_details",
                    "supplementary detail",
                )
                _validate_source_entries(
                    body.get("supplementary_snippets"),
                    "supplementary_snippets",
                    "supplementary snippet",
                )
                _validate_source_entries(
                    body.get("supplementary_excerpts"),
                    "supplementary_excerpts",
                    "supplementary excerpt",
                )
                _validate_source_entries(
                    body.get("ancillary_items"),
                    "ancillary_items",
                    "ancillary item",
                )
                _validate_source_entries(
                    body.get("ancillary_records"),
                    "ancillary_records",
                    "ancillary record",
                )
                _validate_source_entries(
                    body.get("ancillary_data"),
                    "ancillary_data",
                    "ancillary data",
                )
                _validate_source_entries(
                    body.get("ancillary_details"),
                    "ancillary_details",
                    "ancillary detail",
                )
                _validate_source_entries(
                    body.get("ancillary_snippets"),
                    "ancillary_snippets",
                    "ancillary snippet",
                )
                _validate_source_entries(
                    body.get("ancillary_excerpts"),
                    "ancillary_excerpts",
                    "ancillary excerpt",
                )
                _validate_source_entries(
                    body.get("extra_items"),
                    "extra_items",
                    "extra item",
                )
                _validate_source_entries(
                    body.get("extra_records"),
                    "extra_records",
                    "extra record",
                )
                _validate_source_entries(
                    body.get("extra_data"),
                    "extra_data",
                    "extra data",
                )
                _validate_source_entries(
                    body.get("extra_details"),
                    "extra_details",
                    "extra detail",
                )
                _validate_source_entries(
                    body.get("extra_snippets"),
                    "extra_snippets",
                    "extra snippet",
                )
                _validate_source_entries(
                    body.get("extra_excerpts"),
                    "extra_excerpts",
                    "extra excerpt",
                )
                _validate_source_entries(
                    body.get("additional_items"),
                    "additional_items",
                    "additional item",
                )
                _validate_source_entries(
                    body.get("additional_records"),
                    "additional_records",
                    "additional record",
                )
                _validate_source_entries(
                    body.get("additional_data"),
                    "additional_data",
                    "additional data",
                )
                _validate_source_entries(
                    body.get("additional_details"),
                    "additional_details",
                    "additional detail",
                )
                _validate_source_entries(
                    body.get("additional_snippets"),
                    "additional_snippets",
                    "additional snippet",
                )
                _validate_source_entries(
                    body.get("additional_excerpts"),
                    "additional_excerpts",
                    "additional excerpt",
                )
                _validate_source_entries(
                    body.get("further_items"),
                    "further_items",
                    "further item",
                )
                _validate_source_entries(
                    body.get("further_records"),
                    "further_records",
                    "further record",
                )
                _validate_source_entries(
                    body.get("further_data"),
                    "further_data",
                    "further data",
                )
                _validate_source_entries(
                    body.get("further_details"),
                    "further_details",
                    "further detail",
                )
                _validate_source_entries(
                    body.get("further_snippets"),
                    "further_snippets",
                    "further snippet",
                )
                _validate_source_entries(
                    body.get("further_excerpts"),
                    "further_excerpts",
                    "further excerpt",
                )
                _validate_source_entries(
                    body.get("more_items"),
                    "more_items",
                    "more item",
                )
                _validate_source_entries(
                    body.get("more_records"),
                    "more_records",
                    "more record",
                )
                _validate_source_entries(
                    body.get("more_data"),
                    "more_data",
                    "more data",
                )
                _validate_source_entries(
                    body.get("more_details"),
                    "more_details",
                    "more detail",
                )
                _validate_source_entries(
                    body.get("more_snippets"),
                    "more_snippets",
                    "more snippet",
                )
                _validate_source_entries(
                    body.get("more_excerpts"),
                    "more_excerpts",
                    "more excerpt",
                )
                _validate_source_entries(
                    body.get("other_items"),
                    "other_items",
                    "other item",
                )
                _validate_source_entries(
                    body.get("other_records"),
                    "other_records",
                    "other record",
                )
                _validate_source_entries(
                    body.get("other_data"),
                    "other_data",
                    "other data",
                )
                _validate_source_entries(
                    body.get("other_details"),
                    "other_details",
                    "other detail",
                )
                _validate_source_entries(
                    body.get("other_snippets"),
                    "other_snippets",
                    "other snippet",
                )
                _validate_source_entries(
                    body.get("other_excerpts"),
                    "other_excerpts",
                    "other excerpt",
                )
                _validate_source_entries(
                    body.get("remaining_items"),
                    "remaining_items",
                    "remaining item",
                )
                _validate_source_entries(
                    body.get("remaining_records"),
                    "remaining_records",
                    "remaining record",
                )
                _validate_source_entries(
                    body.get("remaining_data"),
                    "remaining_data",
                    "remaining data",
                )
                _validate_source_entries(
                    body.get("remaining_details"),
                    "remaining_details",
                    "remaining detail",
                )
                _validate_source_entries(
                    body.get("remaining_snippets"),
                    "remaining_snippets",
                    "remaining snippet",
                )
                _validate_source_entries(
                    body.get("remaining_excerpts"),
                    "remaining_excerpts",
                    "remaining excerpt",
                )
                _validate_source_entries(
                    body.get("leftover_items"),
                    "leftover_items",
                    "leftover item",
                )
                _validate_source_entries(
                    body.get("leftover_records"),
                    "leftover_records",
                    "leftover record",
                )
                _validate_source_entries(
                    body.get("leftover_data"),
                    "leftover_data",
                    "leftover data",
                )
                _validate_source_entries(
                    body.get("leftover_details"),
                    "leftover_details",
                    "leftover detail",
                )
                _validate_source_entries(
                    body.get("leftover_snippets"),
                    "leftover_snippets",
                    "leftover snippet",
                )
                _validate_source_entries(
                    body.get("leftover_excerpts"),
                    "leftover_excerpts",
                    "leftover excerpt",
                )
                _validate_source_entries(
                    body.get("residual_items"),
                    "residual_items",
                    "residual item",
                )
                _validate_source_entries(
                    body.get("residual_records"),
                    "residual_records",
                    "residual record",
                )
                _validate_source_entries(
                    body.get("residual_data"),
                    "residual_data",
                    "residual data",
                )
                _validate_source_entries(
                    body.get("residual_details"),
                    "residual_details",
                    "residual detail",
                )
                _validate_source_entries(
                    body.get("residual_snippets"),
                    "residual_snippets",
                    "residual snippet",
                )
                _validate_source_entries(
                    body.get("residual_excerpts"),
                    "residual_excerpts",
                    "residual excerpt",
                )
                _validate_source_entries(
                    body.get("outstanding_items"),
                    "outstanding_items",
                    "outstanding item",
                )
                _validate_source_entries(
                    body.get("outstanding_records"),
                    "outstanding_records",
                    "outstanding record",
                )
                _validate_source_entries(
                    body.get("outstanding_data"),
                    "outstanding_data",
                    "outstanding data",
                )
                _validate_source_entries(
                    body.get("outstanding_details"),
                    "outstanding_details",
                    "outstanding detail",
                )
                _validate_source_entries(
                    body.get("outstanding_snippets"),
                    "outstanding_snippets",
                    "outstanding snippet",
                )
                _validate_source_entries(
                    body.get("outstanding_excerpts"),
                    "outstanding_excerpts",
                    "outstanding excerpt",
                )
                _validate_source_entries(
                    body.get("supplemental_items"),
                    "supplemental_items",
                    "supplemental item",
                )
                _validate_source_entries(
                    body.get("supplemental_records"),
                    "supplemental_records",
                    "supplemental record",
                )
                _validate_source_entries(
                    body.get("supplemental_data"),
                    "supplemental_data",
                    "supplemental data",
                )
                _validate_source_entries(
                    body.get("supplemental_details"),
                    "supplemental_details",
                    "supplemental detail",
                )
                _validate_source_entries(
                    body.get("supplemental_snippets"),
                    "supplemental_snippets",
                    "supplemental snippet",
                )
                _validate_source_entries(
                    body.get("supplemental_excerpts"),
                    "supplemental_excerpts",
                    "supplemental excerpt",
                )
                _validate_source_entries(
                    body.get("secondary_items"),
                    "secondary_items",
                    "secondary item",
                )
                _validate_source_entries(
                    body.get("secondary_records"),
                    "secondary_records",
                    "secondary record",
                )
                _validate_source_entries(
                    body.get("secondary_data"),
                    "secondary_data",
                    "secondary data",
                )
                _validate_source_entries(
                    body.get("secondary_details"),
                    "secondary_details",
                    "secondary detail",
                )
                _validate_source_entries(
                    body.get("secondary_snippets"),
                    "secondary_snippets",
                    "secondary snippet",
                )
                _validate_source_entries(
                    body.get("secondary_excerpts"),
                    "secondary_excerpts",
                    "secondary excerpt",
                )
                _validate_source_entries(
                    body.get("tertiary_items"),
                    "tertiary_items",
                    "tertiary item",
                )
                _validate_source_entries(
                    body.get("tertiary_records"),
                    "tertiary_records",
                    "tertiary record",
                )
                _validate_source_entries(
                    body.get("tertiary_data"),
                    "tertiary_data",
                    "tertiary data",
                )
                _validate_source_entries(
                    body.get("tertiary_details"),
                    "tertiary_details",
                    "tertiary detail",
                )
                _validate_source_entries(
                    body.get("tertiary_snippets"),
                    "tertiary_snippets",
                    "tertiary snippet",
                )
                _validate_source_entries(
                    body.get("tertiary_excerpts"),
                    "tertiary_excerpts",
                    "tertiary excerpt",
                )
                _validate_source_entries(
                    body.get("peripheral_items"),
                    "peripheral_items",
                    "peripheral item",
                )
                _validate_source_entries(
                    body.get("peripheral_records"),
                    "peripheral_records",
                    "peripheral record",
                )
                _validate_source_entries(
                    body.get("peripheral_data"),
                    "peripheral_data",
                    "peripheral data",
                )
                _validate_source_entries(
                    body.get("peripheral_details"),
                    "peripheral_details",
                    "peripheral detail",
                )
                _validate_source_entries(
                    body.get("peripheral_snippets"),
                    "peripheral_snippets",
                    "peripheral snippet",
                )
                _validate_source_entries(
                    body.get("peripheral_excerpts"),
                    "peripheral_excerpts",
                    "peripheral excerpt",
                )
                _validate_source_entries(
                    body.get("marginal_items"),
                    "marginal_items",
                    "marginal item",
                )
                _validate_source_entries(
                    body.get("marginal_records"),
                    "marginal_records",
                    "marginal record",
                )
                _validate_source_entries(
                    body.get("marginal_data"),
                    "marginal_data",
                    "marginal data",
                )
                _validate_source_entries(
                    body.get("marginal_details"),
                    "marginal_details",
                    "marginal detail",
                )
                _validate_source_entries(
                    body.get("marginal_snippets"),
                    "marginal_snippets",
                    "marginal snippet",
                )
                _validate_source_entries(
                    body.get("marginal_excerpts"),
                    "marginal_excerpts",
                    "marginal excerpt",
                )
                _validate_source_entries(
                    body.get("incidental_items"),
                    "incidental_items",
                    "incidental item",
                )
                _validate_source_entries(
                    body.get("incidental_records"),
                    "incidental_records",
                    "incidental record",
                )
                _validate_source_entries(
                    body.get("incidental_data"),
                    "incidental_data",
                    "incidental data",
                )
                _validate_source_entries(
                    body.get("incidental_details"),
                    "incidental_details",
                    "incidental detail",
                )
                _validate_source_entries(
                    body.get("incidental_snippets"),
                    "incidental_snippets",
                    "incidental snippet",
                )
                _validate_source_entries(
                    body.get("incidental_excerpts"),
                    "incidental_excerpts",
                    "incidental excerpt",
                )
                _validate_source_entries(
                    body.get("minor_items"),
                    "minor_items",
                    "minor item",
                )
                _validate_source_entries(
                    body.get("minor_records"),
                    "minor_records",
                    "minor record",
                )
                _validate_source_entries(
                    body.get("minor_data"),
                    "minor_data",
                    "minor data",
                )
                _validate_source_entries(
                    body.get("minor_details"),
                    "minor_details",
                    "minor detail",
                )
                _validate_source_entries(
                    body.get("minor_snippets"),
                    "minor_snippets",
                    "minor snippet",
                )
                _validate_source_entries(
                    body.get("minor_excerpts"),
                    "minor_excerpts",
                    "minor excerpt",
                )
                _validate_source_entries(
                    body.get("subordinate_items"),
                    "subordinate_items",
                    "subordinate item",
                )
                _validate_source_entries(
                    body.get("subordinate_records"),
                    "subordinate_records",
                    "subordinate record",
                )
                _validate_source_entries(
                    body.get("subordinate_data"),
                    "subordinate_data",
                    "subordinate data",
                )
                _validate_source_entries(
                    body.get("subordinate_details"),
                    "subordinate_details",
                    "subordinate detail",
                )
                _validate_source_entries(
                    body.get("subordinate_snippets"),
                    "subordinate_snippets",
                    "subordinate snippet",
                )
                _validate_source_entries(
                    body.get("subordinate_excerpts"),
                    "subordinate_excerpts",
                    "subordinate excerpt",
                )
                _validate_source_entries(
                    body.get("fringe_items"),
                    "fringe_items",
                    "fringe item",
                )
                _validate_source_entries(
                    body.get("fringe_records"),
                    "fringe_records",
                    "fringe record",
                )
                _validate_source_entries(
                    body.get("fringe_data"),
                    "fringe_data",
                    "fringe data",
                )
                _validate_source_entries(
                    body.get("fringe_details"),
                    "fringe_details",
                    "fringe detail",
                )
                _validate_source_entries(
                    body.get("fringe_snippets"),
                    "fringe_snippets",
                    "fringe snippet",
                )
                _validate_source_entries(
                    body.get("fringe_excerpts"),
                    "fringe_excerpts",
                    "fringe excerpt",
                )
                _validate_source_entries(
                    body.get("tangential_items"),
                    "tangential_items",
                    "tangential item",
                )
                _validate_source_entries(
                    body.get("tangential_records"),
                    "tangential_records",
                    "tangential record",
                )
                _validate_source_entries(
                    body.get("tangential_data"),
                    "tangential_data",
                    "tangential data",
                )
                _validate_source_entries(
                    body.get("tangential_details"),
                    "tangential_details",
                    "tangential detail",
                )
                _validate_source_entries(
                    body.get("tangential_snippets"),
                    "tangential_snippets",
                    "tangential snippet",
                )
                _validate_source_entries(
                    body.get("tangential_excerpts"),
                    "tangential_excerpts",
                    "tangential excerpt",
                )
                _validate_source_entries(
                    body.get("extraneous_items"),
                    "extraneous_items",
                    "extraneous item",
                )
                _validate_source_entries(
                    body.get("extraneous_records"),
                    "extraneous_records",
                    "extraneous record",
                )
                _validate_source_entries(
                    body.get("extraneous_data"),
                    "extraneous_data",
                    "extraneous data",
                )
                _validate_source_entries(
                    body.get("extraneous_details"),
                    "extraneous_details",
                    "extraneous detail",
                )
                _validate_source_entries(
                    body.get("extraneous_snippets"),
                    "extraneous_snippets",
                    "extraneous snippet",
                )
                _validate_source_entries(
                    body.get("extraneous_excerpts"),
                    "extraneous_excerpts",
                    "extraneous excerpt",
                )
                _validate_source_entries(
                    body.get("superfluous_items"),
                    "superfluous_items",
                    "superfluous item",
                )
                _validate_source_entries(
                    body.get("superfluous_records"),
                    "superfluous_records",
                    "superfluous record",
                )
                _validate_source_entries(
                    body.get("superfluous_data"),
                    "superfluous_data",
                    "superfluous data",
                )
                _validate_source_entries(
                    body.get("superfluous_details"),
                    "superfluous_details",
                    "superfluous detail",
                )
                _validate_source_entries(
                    body.get("superfluous_snippets"),
                    "superfluous_snippets",
                    "superfluous snippet",
                )
                _validate_source_entries(
                    body.get("superfluous_excerpts"),
                    "superfluous_excerpts",
                    "superfluous excerpt",
                )
                _validate_source_entries(
                    body.get("redundant_items"),
                    "redundant_items",
                    "redundant item",
                )
                _validate_source_entries(
                    body.get("redundant_records"),
                    "redundant_records",
                    "redundant record",
                )
                _validate_source_entries(
                    body.get("redundant_data"),
                    "redundant_data",
                    "redundant data",
                )
                _validate_source_entries(
                    body.get("redundant_details"),
                    "redundant_details",
                    "redundant detail",
                )
                _validate_source_entries(
                    body.get("redundant_snippets"),
                    "redundant_snippets",
                    "redundant snippet",
                )
                _validate_source_entries(
                    body.get("redundant_excerpts"),
                    "redundant_excerpts",
                    "redundant excerpt",
                )
                _validate_source_entries(
                    body.get("unnecessary_items"),
                    "unnecessary_items",
                    "unnecessary item",
                )
                _validate_source_entries(
                    body.get("unnecessary_records"),
                    "unnecessary_records",
                    "unnecessary record",
                )
                _validate_source_entries(
                    body.get("unnecessary_data"),
                    "unnecessary_data",
                    "unnecessary data",
                )
                _validate_source_entries(
                    body.get("unnecessary_details"),
                    "unnecessary_details",
                    "unnecessary detail",
                )
                _validate_source_entries(
                    body.get("unnecessary_snippets"),
                    "unnecessary_snippets",
                    "unnecessary snippet",
                )
                _validate_source_entries(
                    body.get("unnecessary_excerpts"),
                    "unnecessary_excerpts",
                    "unnecessary excerpt",
                )
                _validate_source_entries(
                    body.get("needless_items"),
                    "needless_items",
                    "needless item",
                )
                _validate_source_entries(
                    body.get("needless_records"),
                    "needless_records",
                    "needless record",
                )
                _validate_source_entries(
                    body.get("needless_data"),
                    "needless_data",
                    "needless data",
                )
                _validate_source_entries(
                    body.get("needless_details"),
                    "needless_details",
                    "needless detail",
                )
                _validate_source_entries(
                    body.get("needless_snippets"),
                    "needless_snippets",
                    "needless snippet",
                )
                _validate_source_entries(
                    body.get("needless_excerpts"),
                    "needless_excerpts",
                    "needless excerpt",
                )
                _validate_source_entries(
                    body.get("gratuitous_items"),
                    "gratuitous_items",
                    "gratuitous item",
                )
                _validate_source_entries(
                    body.get("gratuitous_records"),
                    "gratuitous_records",
                    "gratuitous record",
                )
                _validate_source_entries(
                    body.get("gratuitous_data"),
                    "gratuitous_data",
                    "gratuitous data",
                )
                _validate_source_entries(
                    body.get("gratuitous_details"),
                    "gratuitous_details",
                    "gratuitous detail",
                )
                _validate_source_entries(
                    body.get("gratuitous_snippets"),
                    "gratuitous_snippets",
                    "gratuitous snippet",
                )
                _validate_source_entries(
                    body.get("gratuitous_excerpts"),
                    "gratuitous_excerpts",
                    "gratuitous excerpt",
                )
                _validate_source_entries(
                    body.get("surplus_items"),
                    "surplus_items",
                    "surplus item",
                )
                _validate_source_entries(
                    body.get("surplus_records"),
                    "surplus_records",
                    "surplus record",
                )
                _validate_source_entries(
                    body.get("surplus_data"),
                    "surplus_data",
                    "surplus data",
                )
                _validate_source_entries(
                    body.get("surplus_details"),
                    "surplus_details",
                    "surplus detail",
                )
                _validate_source_entries(
                    body.get("surplus_snippets"),
                    "surplus_snippets",
                    "surplus snippet",
                )
                _validate_source_entries(
                    body.get("surplus_excerpts"),
                    "surplus_excerpts",
                    "surplus excerpt",
                )
                _validate_source_entries(
                    body.get("excessive_items"),
                    "excessive_items",
                    "excessive item",
                )
                _validate_source_entries(
                    body.get("excessive_records"),
                    "excessive_records",
                    "excessive record",
                )
                _validate_source_entries(
                    body.get("excessive_data"),
                    "excessive_data",
                    "excessive data",
                )
                _validate_source_entries(
                    body.get("excessive_details"),
                    "excessive_details",
                    "excessive detail",
                )
                _validate_source_entries(
                    body.get("excessive_snippets"),
                    "excessive_snippets",
                    "excessive snippet",
                )
                _validate_source_entries(
                    body.get("excessive_excerpts"),
                    "excessive_excerpts",
                    "excessive excerpt",
                )
                _validate_source_entries(
                    body.get("overabundant_items"),
                    "overabundant_items",
                    "overabundant item",
                )
                _validate_source_entries(
                    body.get("overabundant_records"),
                    "overabundant_records",
                    "overabundant record",
                )
                _validate_source_entries(
                    body.get("overabundant_data"),
                    "overabundant_data",
                    "overabundant data",
                )
                _validate_source_entries(
                    body.get("overabundant_details"),
                    "overabundant_details",
                    "overabundant detail",
                )
                _validate_source_entries(
                    body.get("overabundant_snippets"),
                    "overabundant_snippets",
                    "overabundant snippet",
                )
                _validate_source_entries(
                    body.get("overabundant_excerpts"),
                    "overabundant_excerpts",
                    "overabundant excerpt",
                )
                _validate_source_entries(
                    body.get("excess_items"),
                    "excess_items",
                    "excess item",
                )
                _validate_source_entries(
                    body.get("excess_records"),
                    "excess_records",
                    "excess record",
                )
                _validate_source_entries(
                    body.get("excess_data"),
                    "excess_data",
                    "excess data",
                )
                _validate_source_entries(
                    body.get("excess_details"),
                    "excess_details",
                    "excess detail",
                )
                _validate_source_entries(
                    body.get("excess_snippets"),
                    "excess_snippets",
                    "excess snippet",
                )
                _validate_source_entries(
                    body.get("excess_excerpts"),
                    "excess_excerpts",
                    "excess excerpt",
                )
                _validate_source_entries(
                    body.get("inordinate_items"),
                    "inordinate_items",
                    "inordinate item",
                )
                _validate_source_entries(
                    body.get("inordinate_records"),
                    "inordinate_records",
                    "inordinate record",
                )
                _validate_source_entries(
                    body.get("inordinate_data"),
                    "inordinate_data",
                    "inordinate data",
                )
                _validate_source_entries(
                    body.get("inordinate_details"),
                    "inordinate_details",
                    "inordinate detail",
                )
                _validate_source_entries(
                    body.get("inordinate_snippets"),
                    "inordinate_snippets",
                    "inordinate snippet",
                )
                _validate_source_entries(
                    body.get("inordinate_excerpts"),
                    "inordinate_excerpts",
                    "inordinate excerpt",
                )
                _validate_source_entries(
                    body.get("undue_items"),
                    "undue_items",
                    "undue item",
                )
                _validate_source_entries(
                    body.get("undue_records"),
                    "undue_records",
                    "undue record",
                )
                _validate_source_entries(
                    body.get("undue_data"),
                    "undue_data",
                    "undue data",
                )
                _validate_source_entries(
                    body.get("undue_details"),
                    "undue_details",
                    "undue detail",
                )
                _validate_source_entries(
                    body.get("undue_snippets"),
                    "undue_snippets",
                    "undue snippet",
                )
                _validate_source_entries(
                    body.get("undue_excerpts"),
                    "undue_excerpts",
                    "undue excerpt",
                )
                _validate_source_entries(
                    body.get("overmuch_items"),
                    "overmuch_items",
                    "overmuch item",
                )
                _validate_source_entries(
                    body.get("overmuch_records"),
                    "overmuch_records",
                    "overmuch record",
                )
                _validate_source_entries(
                    body.get("overmuch_data"),
                    "overmuch_data",
                    "overmuch data",
                )
                _validate_source_entries(
                    body.get("overmuch_details"),
                    "overmuch_details",
                    "overmuch detail",
                )
                _validate_source_entries(
                    body.get("overmuch_snippets"),
                    "overmuch_snippets",
                    "overmuch snippet",
                )
                _validate_source_entries(
                    body.get("overmuch_excerpts"),
                    "overmuch_excerpts",
                    "overmuch excerpt",
                )
                _validate_grounding_metadata(
                    body.get("grounding_metadata")
                )
            choices = body["choices"]
            if isinstance(choices, list) and len(choices) > 1:
                # The request asks for one completion:
                # a reply carrying several choices names
                # no single answer, and returning the
                # first would score an arbitrary pick as
                # the model's response while dropping
                # the rest silently.
                raise TypeError("response carries more than one choice")
            choice = choices[0]
            if isinstance(choice, dict):
                index = choice.get("index")
                if index is not None and (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index != 0
                ):
                    # The sole choice of a one-completion
                    # reply is index zero: any other index
                    # (a later completion with the first
                    # missing, or a malformed value) names
                    # a reply whose answer cannot be
                    # vouched for, so it fails instead of
                    # being scored. An omitted or null
                    # index stays accepted, as compatible
                    # local runtimes may omit the field.
                    raise TypeError("choice index is not zero")
                if choice.get("delta") is not None:
                    # A delta is the streaming-chunk carrier:
                    # one sitting beside the message names
                    # two answer carriers in a reply that was
                    # never asked to stream, and returning
                    # the message text would drop whichever
                    # words the delta carried while scoring
                    # the rest as the complete answer. The
                    # delta itself is not echoed. A null or
                    # omitted delta stays accepted, as
                    # compatible runtimes may send one.
                    raise TypeError("choice carries a delta beside its message")
                native_finish_reason = choice.get("native_finish_reason")
                if native_finish_reason is not None and (
                    not isinstance(native_finish_reason, str)
                    or not native_finish_reason.strip()
                ):
                    # A native finish reason that is present
                    # but not usable text names a terminal
                    # state nobody can read, as a malformed
                    # finish_reason does: ignoring it beside
                    # real text scores a reply whose stopping
                    # state is broken as a clean answer. Any
                    # non-blank provider spelling, and a null
                    # or omitted field, stay accepted, as
                    # compatible runtimes spell their native
                    # terminal states their own way.
                    raise TypeError("choice native_finish_reason is not text")
                if isinstance(native_finish_reason, str) and (
                    _contains_unassigned_or_private_use(native_finish_reason)
                ):
                    # A native finish reason carrying an
                    # unassigned or private-use character
                    # is non-blank text yet shows as a box
                    # or blank in listings, so the terminal
                    # state cannot be read, as response
                    # identities already refuse it by name.
                    raise TypeError(
                        "choice native_finish_reason must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(native_finish_reason, str) and (
                    _contains_orphan_mark(native_finish_reason)
                ):
                    # An orphan combining mark in the
                    # native finish reason renders on a
                    # dotted placeholder or vanishes in
                    # listings yet names a different
                    # terminal state the same way.
                    raise TypeError(
                        "choice native_finish_reason must not contain "
                        "orphan combining marks"
                    )
                stop_reason = choice.get("stop_reason")
                if stop_reason is not None and (
                    not isinstance(stop_reason, str)
                    or not stop_reason.strip()
                ):
                    # A stop reason that is present but not
                    # usable text names a terminal state
                    # nobody can read, as a malformed native
                    # finish reason does: ignoring it beside
                    # real text scores a reply whose stopping
                    # state is broken as a clean answer. Any
                    # non-blank provider spelling, and a null
                    # or omitted field, stay accepted, as
                    # compatible runtimes spell their terminal
                    # states their own way.
                    raise TypeError("choice stop_reason is not text")
                if isinstance(stop_reason, str) and (
                    _contains_unassigned_or_private_use(stop_reason)
                ):
                    # A stop reason carrying an unassigned
                    # or private-use character is non-blank
                    # text yet shows as a box or blank in
                    # listings, so the terminal state
                    # cannot be read, as a malformed
                    # native finish reason cannot.
                    raise TypeError(
                        "choice stop_reason must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(stop_reason, str) and _contains_orphan_mark(
                    stop_reason
                ):
                    # An orphan combining mark in the stop
                    # reason renders on a dotted
                    # placeholder or vanishes in listings
                    # yet names a different terminal state
                    # the same way. A mark riding on a
                    # letter stays valid.
                    raise TypeError(
                        "choice stop_reason must not contain "
                        "orphan combining marks"
                    )
                stop_sequence = choice.get("stop_sequence")
                if stop_sequence is not None and not isinstance(
                    stop_sequence, str
                ):
                    # A stop sequence that is present but
                    # not text names a stopping trigger
                    # nobody can read, as a malformed stop
                    # reason does: ignoring it beside real
                    # text scores a reply whose stopping
                    # state is broken as a clean answer.
                    # Any text stays accepted, even empty
                    # or whitespace-only, as a matched
                    # sequence may itself be whitespace; a
                    # null or omitted field stays accepted
                    # too.
                    raise TypeError("choice stop_sequence is not text")
                matched_stop = choice.get("matched_stop")
                if matched_stop is not None and not (
                    isinstance(matched_stop, str)
                    or (
                        isinstance(matched_stop, int)
                        and not isinstance(matched_stop, bool)
                        and matched_stop >= 0
                    )
                ):
                    # A matched stop that is present but
                    # neither text nor a token id names a
                    # stopping trigger nobody can read, as
                    # a malformed stop sequence does:
                    # ignoring it beside real text scores a
                    # reply whose stopping state is broken
                    # as a clean answer. Any text stays
                    # accepted, even empty or
                    # whitespace-only, as a matched
                    # sequence may itself be whitespace; a
                    # non-negative token id, and a null or
                    # omitted field, stay accepted too, as
                    # compatible runtimes spell the matched
                    # stop either way.
                    raise TypeError("choice matched_stop is not a stop")
                choice_metadata = choice.get("metadata")
                if choice_metadata is not None and not isinstance(
                    choice_metadata, dict
                ):
                    # Choice metadata that is not an object
                    # cannot be read as the choice's
                    # attached state, as malformed response
                    # metadata cannot: ignoring it beside
                    # real text scores a reply whose
                    # attached state is broken as a clean
                    # answer. An object (even an empty one,
                    # with any inner fields), and a null or
                    # omitted field, stay accepted, as
                    # compatible runtimes may attach their
                    # own shapes.
                    raise TypeError("choice metadata is not an object")
                choice_text = choice.get("text")
                if choice_text is not None and not isinstance(choice_text, str):
                    # The legacy text carrier beside the
                    # message names the same answer state:
                    # a value that is not text beside real
                    # content is a broken response shape,
                    # and ignoring it would score the reply
                    # as a clean answer. Any text (even
                    # empty), and a null or omitted field,
                    # stay accepted, as compatible runtimes
                    # may send any of those shapes.
                    raise TypeError("choice text is not text")
                # Choice filter results whose category or
                # inner fields are malformed carry a
                # filtering state that cannot be read, as
                # prompt filter results do: ignoring them
                # beside real text scores a reply whose
                # safety state is broken as a clean
                # answer. Valid, empty, null and omitted
                # shapes and unknown extra fields stay
                # accepted.
                _validate_content_filter_results(
                    choice.get("content_filter_results"), "choice"
                )
                finish_details = choice.get("finish_details")
                if finish_details is not None:
                    # Finish details that are not an
                    # object, or whose terminal-state text
                    # or flag fields are malformed, name a
                    # stopping state nobody can read, as a
                    # malformed stop reason does: ignoring
                    # them beside real text scores a reply
                    # whose stopping state is broken as a
                    # clean answer. An object (even an
                    # empty one), valid, null and omitted
                    # inner fields, and unknown extra
                    # fields stay accepted, as compatible
                    # runtimes may spell their terminal
                    # states their own way.
                    if not isinstance(finish_details, dict):
                        raise TypeError(
                            "choice finish_details is not an object"
                        )
                    for text_field in (
                        "type",
                        "reason",
                        "finish_reason",
                        "native_finish_reason",
                        "stop_reason",
                    ):
                        value = finish_details.get(text_field)
                        if value is not None and (
                            not isinstance(value, str) or not value.strip()
                        ):
                            raise TypeError(
                                f"choice finish_details {text_field} "
                                "is not text"
                            )
                        if isinstance(value, str) and (
                            _contains_unassigned_or_private_use(value)
                        ):
                            # A finish_details terminal-state
                            # text carrying an unassigned or
                            # private-use character is
                            # non-blank text yet shows as a
                            # box or blank in listings, so
                            # the stopping state cannot be
                            # read, as terminal reasons
                            # already refuse it by name.
                            raise TypeError(
                                f"choice finish_details {text_field} "
                                "must not contain unassigned or "
                                "private-use characters"
                            )
                        if isinstance(value, str) and (
                            _contains_orphan_mark(value)
                        ):
                            # An orphan combining mark in
                            # the finish_details text renders
                            # on a dotted placeholder or
                            # vanishes in listings yet names
                            # a different stopping state the
                            # same way. A mark riding on a
                            # letter stays valid.
                            raise TypeError(
                                f"choice finish_details {text_field} "
                                "must not contain orphan "
                                "combining marks"
                            )
                    for flag_field in ("filtered", "truncated"):
                        flag = finish_details.get(flag_field)
                        if flag is not None and not isinstance(flag, bool):
                            raise TypeError(
                                f"choice finish_details {flag_field} "
                                "is not a boolean"
                            )
                logprobs = choice.get("logprobs")
                if logprobs is not None and not isinstance(logprobs, dict):
                    # A logprobs field that is not an object
                    # cannot be read as the reply's token
                    # probabilities: ignoring it beside real
                    # text scores a reply whose probability
                    # state is broken as a clean answer. An
                    # object (even an empty one), and a null
                    # or omitted field, stay accepted, as
                    # compatible runtimes may send neither.
                    raise TypeError("choice logprobs is not an object")
                if isinstance(logprobs, dict):
                    for entries_field in ("content", "refusal"):
                        entries = logprobs.get(entries_field)
                        if entries is None:
                            continue
                        if not isinstance(entries, list) or any(
                            not isinstance(entry, dict) or not entry
                            for entry in entries
                        ):
                            # Token probability entries that
                            # are not a list of non-empty
                            # objects cannot be read, as
                            # malformed annotations cannot:
                            # keeping the text would score a
                            # reply whose probability state
                            # is broken as a clean answer. A
                            # list of entry objects, an empty
                            # list, and a null or omitted
                            # field stay accepted.
                            raise TypeError(
                                f"choice logprobs {entries_field} is not a list"
                            )
                        checked = list(entries)
                        for entry in entries:
                            top = entry.get("top_logprobs")
                            if top is None:
                                continue
                            if not isinstance(top, list) or any(
                                not isinstance(item, dict) or not item
                                for item in top
                            ):
                                raise TypeError(
                                    "choice logprobs top_logprobs is not a list"
                                )
                            checked.extend(top)
                        for entry in checked:
                            if "token" in entry and not isinstance(
                                entry["token"], str
                            ):
                                # A token that is not text
                                # names no token at all, so
                                # the probability beside it
                                # cannot be read as belonging
                                # to the reply.
                                raise TypeError(
                                    "choice logprobs token is not text"
                                )
                            if "logprob" in entry and (
                                isinstance(entry["logprob"], bool)
                                or not isinstance(entry["logprob"], (int, float))
                                or not math.isfinite(entry["logprob"])
                            ):
                                # A log probability that is
                                # not a finite number is broken
                                # probability state, not a
                                # zero: ignoring it beside real
                                # text would file the answer
                                # with probabilities nobody can
                                # read. Omitted token and
                                # logprob fields stay accepted.
                                raise TypeError(
                                    "choice logprobs logprob is not a number"
                                )
                            token_bytes = entry.get("bytes")
                            if token_bytes is not None and (
                                not isinstance(token_bytes, list)
                                or any(
                                    isinstance(value, bool)
                                    or not isinstance(value, int)
                                    or not 0 <= value <= 255
                                    for value in token_bytes
                                )
                            ):
                                # A token bytes field that
                                # is not a list of byte
                                # values names no token
                                # encoding at all, so the
                                # probability beside it
                                # cannot be read as belonging
                                # to the reply, as a non-text
                                # token cannot. A list of
                                # byte values (even an empty
                                # one), and a null or omitted
                                # field, stay accepted.
                                raise TypeError(
                                    "choice logprobs bytes is not a byte list"
                                )
                    # The legacy logprobs spelling carries
                    # parallel tokens, token_logprobs,
                    # top_logprobs and text_offset lists
                    # instead of entry objects: malformed
                    # values there are the same broken
                    # probability state, and ignoring them
                    # beside real text scores a reply whose
                    # probabilities cannot be read as a
                    # clean answer. Valid lists (a null
                    # token_logprobs or top_logprobs entry
                    # names no probability for that token),
                    # empty lists, and null or omitted
                    # fields stay accepted, as compatible
                    # runtimes may send either spelling.
                    legacy_tokens = logprobs.get("tokens")
                    if legacy_tokens is not None and (
                        not isinstance(legacy_tokens, list)
                        or any(
                            not isinstance(token, str)
                            for token in legacy_tokens
                        )
                    ):
                        raise TypeError(
                            "choice logprobs tokens is not a text list"
                        )
                    legacy_token_logprobs = logprobs.get("token_logprobs")
                    if legacy_token_logprobs is not None and (
                        not isinstance(legacy_token_logprobs, list)
                        or any(
                            value is not None
                            and (
                                isinstance(value, bool)
                                or not isinstance(value, (int, float))
                                or not math.isfinite(value)
                            )
                            for value in legacy_token_logprobs
                        )
                    ):
                        raise TypeError(
                            "choice logprobs token_logprobs is not a number list"
                        )
                    legacy_top_logprobs = logprobs.get("top_logprobs")
                    if legacy_top_logprobs is not None and (
                        not isinstance(legacy_top_logprobs, list)
                        or any(
                            entry is not None
                            and (
                                not isinstance(entry, dict)
                                or any(
                                    isinstance(value, bool)
                                    or not isinstance(value, (int, float))
                                    or not math.isfinite(value)
                                    for value in entry.values()
                                )
                            )
                            for entry in legacy_top_logprobs
                        )
                    ):
                        raise TypeError(
                            "choice logprobs top_logprobs is not a probability list"
                        )
                    legacy_text_offset = logprobs.get("text_offset")
                    if legacy_text_offset is not None and (
                        not isinstance(legacy_text_offset, list)
                        or any(
                            isinstance(value, bool)
                            or not isinstance(value, int)
                            or value < 0
                            for value in legacy_text_offset
                        )
                    ):
                        raise TypeError(
                            "choice logprobs text_offset is not an offset list"
                        )
                token_ids = choice.get("token_ids")
                if token_ids is not None and (
                    not isinstance(token_ids, list)
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        for value in token_ids
                    )
                ):
                    # Token ids that are not a list of
                    # non-negative token numbers name no
                    # token sequence at all, as a malformed
                    # matched_stop token id does: ignoring
                    # them beside real text scores a reply
                    # whose token state is broken as a
                    # clean answer. A list of token ids
                    # (even an empty one), and a null or
                    # omitted field, stay accepted, as
                    # compatible runtimes may send neither,
                    # and unknown extra fields stay
                    # accepted too.
                    raise TypeError(
                        "choice token_ids is not a token id list"
                    )
            finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
            if finish_reason in ("length", "content_filter", "tool_calls", "function_call"):
                # A reply cut off by the length limit,
                # stopped by a content filter, or ending
                # in a tool or function call is not a
                # complete answer: returning any text
                # beside it scores a partial or tool-bound
                # reply as the model's full response and
                # hides why it stopped. Name the terminal
                # state as the failure it is.
                raise RuntimeError(
                    f"Model endpoint reply ended with finish_reason {finish_reason}"
                )
            if finish_reason not in (None, "stop"):
                # Any other finish value (an unknown
                # string, a differently-cased stop, a
                # blank, or a non-string) names a terminal
                # state this client cannot vouch for as a
                # completed answer, so it fails instead of
                # being scored as one. The untrusted value
                # itself is not echoed. A missing or null
                # finish reason and a plain stop stay
                # accepted, as compatible local runtimes
                # may omit the field.
                raise RuntimeError(
                    "Model endpoint reply ended with an unexpected finish_reason"
                )
            message = choice["message"]
            if isinstance(message, dict):
                role = message.get("role")
                if role is not None and role != "assistant":
                    # Only an assistant message carries the
                    # model's answer: text under a tool,
                    # user, or malformed role is some other
                    # party's words, and returning it scores
                    # them as the model's response. The
                    # untrusted role value is not echoed. An
                    # omitted or null role stays accepted,
                    # as compatible local runtimes may omit
                    # the field.
                    raise TypeError("message role is not assistant")
            refusal = message.get("refusal") if isinstance(message, dict) else None
            if refusal is not None and not isinstance(refusal, str):
                # A refusal field that is not text is a
                # broken response shape, as a refusal part
                # without text already is: ignoring it
                # beside real content would score a reply
                # whose refusal state cannot be read as a
                # clean answer. A null or omitted refusal
                # stays accepted, as compatible runtimes
                # may send one.
                raise TypeError("message refusal is not text")
            if isinstance(refusal, str) and refusal.strip():
                # A refusal carries no answer even when
                # the content beside it is empty text:
                # returning that empty string scores the
                # refusal as an ordinary wrong answer
                # instead of naming it. The refusal text
                # itself is not echoed into the error.
                raise RuntimeError("Model endpoint returned a refusal")
            if isinstance(message, dict):
                message_metadata = message.get("metadata")
                if message_metadata is not None and not isinstance(
                    message_metadata, dict
                ):
                    # Message metadata that is not an
                    # object cannot be read as the
                    # message's attached state, as
                    # malformed choice metadata cannot:
                    # ignoring it beside real text scores
                    # a reply whose attached state is
                    # broken as a clean answer. An object
                    # (even an empty one, with any inner
                    # fields), and a null or omitted
                    # field, stay accepted, as compatible
                    # runtimes may attach their own shapes.
                    raise TypeError("message metadata is not an object")
                tool_calls = message.get("tool_calls")
                function_call = message.get("function_call")
                if (isinstance(tool_calls, list) and tool_calls) or (
                    isinstance(function_call, dict) and function_call
                ):
                    # A message carrying a tool or function
                    # call is not a completed answer even
                    # when finish_reason says stop or is
                    # omitted and text sits beside the call:
                    # returning that text scores a tool-bound
                    # reply as the model's full response.
                    # The call itself is not echoed.
                    raise RuntimeError(
                        "Model endpoint reply carried a tool call"
                    )
                if tool_calls is not None and not isinstance(tool_calls, list):
                    raise TypeError("message tool_calls is not a list")
                if function_call is not None and not isinstance(
                    function_call, dict
                ):
                    raise TypeError("message function_call is not an object")
                if isinstance(function_call, dict) and not function_call:
                    raise TypeError("message function_call is empty")
                audio = message.get("audio")
                if audio is not None and (
                    not isinstance(audio, dict) or not audio
                ):
                    # An audio field that is not a non-empty
                    # object is a broken response shape, as a
                    # malformed call field already is: ignoring
                    # it beside real text would score a reply
                    # whose audio state cannot be read as a
                    # clean answer. A non-empty audio object
                    # beside text, and a null or omitted audio
                    # field, stay accepted.
                    raise TypeError("message audio is not an object")
                if isinstance(audio, dict):
                    for text_field in ("id", "format", "voice", "name", "language", "codec", "mime_type", "speaker", "encoding", "author", "provider", "source", "role", "title", "model", "data"):
                        value = audio.get(text_field)
                        if value is not None and (
                            not isinstance(value, str) or not value.strip()
                        ):
                            # An audio identity or payload
                            # that is not usable text names
                            # audio nobody can read back, as
                            # a malformed audio field does:
                            # ignoring it beside real text
                            # scores a reply whose audio
                            # state is broken as clean. A
                            # non-blank value, and a null or
                            # omitted field, stay accepted.
                            raise TypeError(
                                f"message audio {text_field} is not text"
                            )
                        if text_field in ("id", "format", "voice", "name", "language", "codec", "mime_type", "speaker", "encoding", "author", "provider", "source", "role", "title", "model") and isinstance(
                            value, str
                        ) and (
                            _contains_unassigned_or_private_use(value)
                        ):
                            # An audio identity, format,
                            # voice, name, language, codec,
                            # mime type, speaker, encoding,
                            # author, provider, source, role,
                            # title or model carrying an
                            # unassigned
                            # or private-use character is
                            # non-blank text yet shows as
                            # a box or blank in listings,
                            # so the audio or its
                            # provenance cannot be read or
                            # matched, as media-part
                            # input-audio format already
                            # refuses it by name. The data
                            # payload and transcript stay
                            # untouched.
                            raise TypeError(
                                f"message audio {text_field} must not "
                                "contain unassigned or private-use "
                                "characters"
                            )
                        if text_field in ("id", "format", "voice", "name", "language", "codec", "mime_type", "speaker", "encoding", "author", "provider", "source", "role", "title", "model") and isinstance(
                            value, str
                        ) and _contains_orphan_mark(value):
                            # An orphan combining mark in the
                            # audio identity renders on a
                            # dotted placeholder or vanishes
                            # in listings yet names
                            # different audio the same way.
                            # A mark riding on a letter
                            # stays valid.
                            raise TypeError(
                                f"message audio {text_field} must not "
                                "contain orphan combining marks"
                            )
                    transcript = audio.get("transcript")
                    if transcript is not None and not isinstance(transcript, str):
                        raise TypeError("message audio transcript is not text")
                    expires_at = audio.get("expires_at")
                    if expires_at is not None and (
                        isinstance(expires_at, bool)
                        or not isinstance(expires_at, int)
                        or expires_at < 0
                    ):
                        raise TypeError("message audio expires_at is not a timestamp")
                    sample_rate = audio.get("sample_rate")
                    if sample_rate is not None and (
                        isinstance(sample_rate, bool)
                        or not isinstance(sample_rate, (int, float))
                        or not math.isfinite(sample_rate)
                        or sample_rate <= 0
                    ):
                        # A sample rate that is not a
                        # positive finite number names no
                        # playback rate at all, as a
                        # malformed expires_at names no
                        # expiry: ignoring it beside real
                        # text scores a reply whose audio
                        # state is broken as clean. A
                        # positive rate, and a null or
                        # omitted field, stay accepted,
                        # and the data payload and
                        # transcript stay untouched.
                        raise TypeError(
                            "message audio sample_rate is not a sample rate"
                        )
                    bit_rate = audio.get("bit_rate")
                    if bit_rate is not None and (
                        isinstance(bit_rate, bool)
                        or not isinstance(bit_rate, (int, float))
                        or not math.isfinite(bit_rate)
                        or bit_rate <= 0
                    ):
                        # A bit rate that is not a positive
                        # finite number names no encoding
                        # rate at all, as a malformed
                        # sample_rate names no playback
                        # rate: ignoring it beside real
                        # text scores a reply whose audio
                        # state is broken as clean. A
                        # positive rate, and a null or
                        # omitted field, stay accepted,
                        # and the data payload and
                        # transcript stay untouched.
                        raise TypeError(
                            "message audio bit_rate is not a bit rate"
                        )
                    duration = audio.get("duration")
                    if duration is not None and (
                        isinstance(duration, bool)
                        or not isinstance(duration, (int, float))
                        or not math.isfinite(duration)
                        or duration < 0
                    ):
                        # A duration that is not a finite
                        # non-negative number names no
                        # length at all, as a malformed
                        # timings duration does not: a
                        # zero length stays accepted, as
                        # an empty clip may report one,
                        # and a null or omitted field
                        # stays accepted too.
                        raise TypeError(
                            "message audio duration is not a duration"
                        )
                    for channel_field in ("channel", "channels"):
                        channel = audio.get(channel_field)
                        if channel is None:
                            continue
                        # A channel state is spelled either
                        # as a positive count (1, 2) or as
                        # readable text (mono, stereo, or
                        # a list of channel names for the
                        # plural field), so only a value
                        # that is none of those names no
                        # channel layout at all: a zero or
                        # negative count, a boolean, a
                        # fractional or non-finite number,
                        # blank or unreadable text, or an
                        # empty or unreadable name list.
                        # Ignoring it beside real text
                        # scores a reply whose audio state
                        # is broken as clean, as a
                        # malformed sample_rate does. A
                        # null or omitted field stays
                        # accepted, and the data payload
                        # and transcript stay untouched.
                        if isinstance(channel, bool):
                            raise TypeError(
                                f"message audio {channel_field} "
                                "is not a channel"
                            )
                        if isinstance(channel, int):
                            if channel <= 0:
                                raise TypeError(
                                    f"message audio {channel_field} "
                                    "is not a channel"
                                )
                            continue
                        if isinstance(channel, str):
                            if not channel.strip():
                                raise TypeError(
                                    f"message audio {channel_field} "
                                    "is not text"
                                )
                            if _contains_unassigned_or_private_use(
                                channel
                            ):
                                raise TypeError(
                                    f"message audio {channel_field} "
                                    "must not contain unassigned or "
                                    "private-use characters"
                                )
                            if _contains_orphan_mark(channel):
                                raise TypeError(
                                    f"message audio {channel_field} "
                                    "must not contain orphan "
                                    "combining marks"
                                )
                            continue
                        if (
                            channel_field == "channels"
                            and isinstance(channel, list)
                            and channel
                            and all(
                                isinstance(name, str)
                                and name.strip()
                                and not _contains_unassigned_or_private_use(
                                    name
                                )
                                and not _contains_orphan_mark(name)
                                for name in channel
                            )
                        ):
                            continue
                        raise TypeError(
                            f"message audio {channel_field} "
                            "is not a channel"
                        )
                    for size_field, size_label in (
                        ("size", "a size"),
                        ("bytes", "a byte count"),
                    ):
                        size_value = audio.get(size_field)
                        if size_value is not None and (
                            isinstance(size_value, bool)
                            or not isinstance(size_value, (int, float))
                            or not math.isfinite(size_value)
                            or size_value <= 0
                            or not float(size_value).is_integer()
                        ):
                            # A size or byte count that is
                            # not a positive whole number
                            # names no payload length at
                            # all, as a malformed bit_rate
                            # names no encoding rate: a
                            # zero, negative, fractional,
                            # boolean, text or non-finite
                            # count beside real text scores
                            # a reply whose audio state is
                            # broken as clean. A positive
                            # whole count (spelled as an
                            # integer or an integral
                            # float), and a null or omitted
                            # field, stay accepted, and the
                            # data payload and transcript
                            # stay untouched.
                            raise TypeError(
                                f"message audio {size_field} "
                                f"is not {size_label}"
                            )
                annotations = message.get("annotations")
                if annotations is not None and (
                    not isinstance(annotations, list)
                    or any(
                        not isinstance(annotation, dict) or not annotation
                        for annotation in annotations
                    )
                ):
                    # Annotations that are not a list of
                    # non-empty objects cannot be read as
                    # the reply's citations: ignoring them
                    # beside real text would score a reply
                    # whose citation state is broken as a
                    # clean answer. A list of annotation
                    # objects, an empty list, and a null or
                    # omitted field stay accepted.
                    raise TypeError("message annotations are not a list")
                _validate_annotation_inner_fields(annotations, "message")
                citations = message.get("citations")
                if citations is not None and (
                    not isinstance(citations, list)
                    or any(
                        not (
                            (isinstance(citation, str) and citation.strip())
                            or (isinstance(citation, dict) and citation)
                        )
                        for citation in citations
                    )
                ):
                    # Citations that are not a list of
                    # non-blank text or non-empty objects
                    # cannot be read as the reply's sources,
                    # as malformed annotations cannot:
                    # ignoring them beside real text scores
                    # a reply whose citation state is broken
                    # as a clean answer. A list of citation
                    # text or objects, an empty list, and a
                    # null or omitted field stay accepted,
                    # as compatible runtimes spell their
                    # citations either way.
                    raise TypeError("message citations are not a list")
                if isinstance(citations, list):
                    _validate_annotation_inner_fields(
                        citations, "message", label="citation"
                    )
                images = message.get("images")
                if images is not None and (
                    not isinstance(images, list)
                    or any(
                        not isinstance(image, dict) or not image
                        for image in images
                    )
                ):
                    # Images that are not a list of
                    # non-empty objects cannot be read as
                    # the reply's image state, as malformed
                    # annotations cannot: ignoring them
                    # beside real text scores a reply whose
                    # image state is broken as a clean
                    # answer. A list of image objects, an
                    # empty list, and a null or omitted
                    # field stay accepted.
                    raise TypeError("message images are not a list")
                if isinstance(images, list):
                    # Image objects whose inner fields are
                    # malformed carry images that cannot
                    # be read: an id, name, format, mime
                    # type, author, provider, source,
                    # role, url, title, language,
                    # model or type that is not usable
                    # text, a width or height that is
                    # not a positive whole number, a
                    # carrier that is not a
                    # non-empty object, or a url that is
                    # not usable text names a broken
                    # image state, as a malformed images
                    # list itself does. Valid, null and
                    # omitted inner fields and unknown
                    # extra fields stay accepted, as
                    # compatible runtimes may send any of
                    # those shapes.
                    for image in images:
                        for text_field in ("id", "name", "format", "mime_type", "author", "provider", "source", "role", "url", "title", "language", "model"):
                            value = image.get(text_field)
                            if value is not None and (
                                not isinstance(value, str)
                                or not value.strip()
                            ):
                                raise TypeError(
                                    "message images "
                                    f"{text_field} is not text"
                                )
                            if isinstance(value, str) and (
                                _contains_unassigned_or_private_use(
                                    value
                                )
                            ):
                                # An image identity, name,
                                # format or mime type carrying
                                # an unassigned or private-use
                                # character is non-blank text
                                # yet shows as a box or blank
                                # in listings, so the image or
                                # its encoding cannot be read
                                # or matched, as audio
                                # identities already refuse
                                # it by name. Image payloads
                                # stay untouched.
                                raise TypeError(
                                    "message images "
                                    f"{text_field} must not "
                                    "contain unassigned or "
                                    "private-use characters"
                                )
                            if isinstance(value, str) and (
                                _contains_orphan_mark(value)
                            ):
                                # An orphan combining mark in
                                # the image identity, name,
                                # format or mime type renders
                                # on a dotted
                                # placeholder or vanishes in
                                # listings yet names a
                                # different image the same
                                # way. A mark riding on a
                                # letter stays valid.
                                raise TypeError(
                                    "message images "
                                    f"{text_field} must not "
                                    "contain orphan combining "
                                    "marks"
                                )
                        image_type = image.get("type")
                        if image_type is not None and (
                            not isinstance(image_type, str)
                            or not image_type.strip()
                        ):
                            raise TypeError(
                                "message images type is not text"
                            )
                        if isinstance(image_type, str) and (
                            _contains_unassigned_or_private_use(
                                image_type
                            )
                        ):
                            # An image type carrying an
                            # unassigned or private-use
                            # character is non-blank text yet
                            # shows as a box or blank in
                            # listings, so the image state
                            # cannot be read or matched, as
                            # audio identities already refuse
                            # it by name.
                            raise TypeError(
                                "message images type must not "
                                "contain unassigned or "
                                "private-use characters"
                            )
                        if isinstance(image_type, str) and (
                            _contains_orphan_mark(image_type)
                        ):
                            # An orphan combining mark in the
                            # image type renders on a dotted
                            # placeholder or vanishes in
                            # listings yet names a different
                            # image state the same way. A
                            # mark riding on a letter stays
                            # valid.
                            raise TypeError(
                                "message images type must not "
                                "contain orphan combining marks"
                            )
                        for dimension_field in ("width", "height"):
                            dimension = image.get(dimension_field)
                            if dimension is not None and (
                                isinstance(dimension, bool)
                                or not isinstance(dimension, (int, float))
                                or not math.isfinite(dimension)
                                or dimension <= 0
                                or not float(dimension).is_integer()
                            ):
                                # A width or height that is
                                # not a positive whole
                                # number names no image
                                # dimension at all, as a
                                # malformed audio size names
                                # no payload length: a zero,
                                # negative, fractional,
                                # boolean, text or
                                # non-finite dimension beside
                                # real text scores a reply
                                # whose image state is broken
                                # as clean. A positive whole
                                # dimension (spelled as an
                                # integer or an integral
                                # float), and a null or
                                # omitted field, stay
                                # accepted, and image
                                # payloads stay untouched.
                                raise TypeError(
                                    "message images "
                                    f"{dimension_field} is not a "
                                    f"{dimension_field}"
                                )
                        carrier = image.get("image_url")
                        if carrier is None:
                            continue
                        if not isinstance(carrier, dict) or not carrier:
                            raise TypeError(
                                "message images image_url is not an object"
                            )
                        url = carrier.get("url")
                        if url is not None and (
                            not isinstance(url, str) or not url.strip()
                        ):
                            raise TypeError(
                                "message images image_url url is not text"
                            )
                        if isinstance(url, str) and (
                            _contains_unassigned_or_private_use(url)
                        ):
                            # An image url carrying an
                            # unassigned or private-use
                            # character is non-blank text yet
                            # shows as a box or blank in
                            # listings, so the image cannot
                            # be read or matched, as
                            # media-part image identities
                            # already refuse it by name.
                            raise TypeError(
                                "message images image_url url "
                                "must not contain unassigned or "
                                "private-use characters"
                            )
                        if isinstance(url, str) and (
                            _contains_orphan_mark(url)
                        ):
                            # An orphan combining mark in the
                            # image url renders on a dotted
                            # placeholder or vanishes in
                            # listings yet names a different
                            # image the same way. A mark
                            # riding on a letter stays valid.
                            raise TypeError(
                                "message images image_url url "
                                "must not contain orphan "
                                "combining marks"
                            )
                        detail = carrier.get("detail")
                        if detail is not None and (
                            not isinstance(detail, str)
                            or not detail.strip()
                        ):
                            raise TypeError(
                                "message images image_url detail "
                                "is not text"
                            )
                        if isinstance(detail, str) and (
                            _contains_unassigned_or_private_use(
                                detail
                            )
                        ):
                            # The detail level names how the
                            # image was read, as media-part
                            # image detail already treats it
                            # as an identity: an unassigned
                            # or private-use character shows
                            # as a box or blank in listings,
                            # so the level cannot be read or
                            # matched.
                            raise TypeError(
                                "message images image_url detail "
                                "must not contain unassigned or "
                                "private-use characters"
                            )
                        if isinstance(detail, str) and (
                            _contains_orphan_mark(detail)
                        ):
                            # An orphan combining mark in the
                            # detail level renders on a
                            # dotted placeholder or vanishes
                            # in listings yet names a
                            # different level the same way.
                            # A mark riding on a letter stays
                            # valid.
                            raise TypeError(
                                "message images image_url detail "
                                "must not contain orphan "
                                "combining marks"
                            )
                        for dimension_field in ("width", "height"):
                            dimension = carrier.get(dimension_field)
                            if dimension is not None and (
                                isinstance(dimension, bool)
                                or not isinstance(dimension, (int, float))
                                or not math.isfinite(dimension)
                                or dimension <= 0
                                or not float(dimension).is_integer()
                            ):
                                # A carrier width or height
                                # that is not a positive
                                # whole number names no
                                # image dimension at all, as
                                # a malformed image width or
                                # height already refuses it
                                # by name: a zero, negative,
                                # fractional, boolean, text
                                # or non-finite dimension
                                # beside real text scores a
                                # reply whose image state is
                                # broken as clean. A positive
                                # whole dimension (spelled
                                # as an integer or an
                                # integral float), and a null
                                # or omitted field, stay
                                # accepted, and image
                                # payloads stay untouched.
                                raise TypeError(
                                    "message images image_url "
                                    f"{dimension_field} is not a "
                                    f"{dimension_field}"
                                )
                reasoning_content = message.get("reasoning_content")
                if reasoning_content is not None and not isinstance(
                    reasoning_content, str
                ):
                    # A reasoning field that is not text is
                    # a broken response shape, as a refusal
                    # field that is not text already is:
                    # ignoring it beside real content would
                    # score a reply whose reasoning state
                    # cannot be read as a clean answer. Any
                    # text (even empty), and a null or
                    # omitted field, stay accepted, as
                    # compatible runtimes may send any of
                    # those shapes.
                    raise TypeError("message reasoning_content is not text")
                name = message.get("name")
                if name is not None and (
                    not isinstance(name, str) or not name.strip()
                ):
                    # A message name that is present but
                    # not usable text names a reply whose
                    # speaker cannot be read, as a malformed
                    # role does: scoring its text files the
                    # answer under a name nobody can trace.
                    # Any non-blank name, and a null or
                    # omitted name, stay accepted, as
                    # compatible runtimes may send neither.
                    raise TypeError("message name is not text")
                if isinstance(name, str) and (
                    _contains_unassigned_or_private_use(name)
                ):
                    # A speaker name carrying an
                    # unassigned or private-use
                    # character is non-blank text yet
                    # shows as a box or blank in
                    # listings, so the reply's speaker
                    # cannot be read, as case
                    # identities already refuse it.
                    raise TypeError(
                        "message name must not contain unassigned or "
                        "private-use characters"
                    )
                if isinstance(name, str) and _contains_orphan_mark(name):
                    # An orphan combining mark in the
                    # speaker name renders on a dotted
                    # placeholder or vanishes in
                    # listings yet names a different
                    # speaker the same way. A mark
                    # riding on a letter stays valid.
                    raise TypeError(
                        "message name must not contain orphan "
                        "combining marks"
                    )
                reasoning = message.get("reasoning")
                if reasoning is not None and not isinstance(reasoning, str):
                    # The reasoning alias carries the same
                    # state as reasoning_content: a value
                    # that is not text beside real content
                    # names reasoning nobody can read, and
                    # ignoring it would score the reply as
                    # a clean answer. Any text (even
                    # empty), and a null or omitted field,
                    # stay accepted.
                    raise TypeError("message reasoning is not text")
                tool_call_id = message.get("tool_call_id")
                if tool_call_id is not None and (
                    not isinstance(tool_call_id, str)
                    or not tool_call_id.strip()
                ):
                    # A tool call identity that is present
                    # but not usable text names a reply
                    # whose call cannot be traced, as a
                    # malformed message name does: scoring
                    # its text files the answer under a
                    # call nobody can match. Any non-blank
                    # identity, and a null or omitted
                    # field, stay accepted.
                    raise TypeError("message tool_call_id is not text")
                if isinstance(tool_call_id, str) and (
                    _contains_unassigned_or_private_use(tool_call_id)
                ):
                    # A tool call identity carrying an
                    # unassigned or private-use
                    # character is non-blank text yet
                    # shows as a box or blank in
                    # listings, so the call cannot be
                    # matched, as case identities
                    # already refuse it by name.
                    raise TypeError(
                        "message tool_call_id must not contain "
                        "unassigned or private-use characters"
                    )
                if isinstance(tool_call_id, str) and (
                    _contains_orphan_mark(tool_call_id)
                ):
                    # An orphan combining mark in the
                    # tool call identity renders on a
                    # dotted placeholder or vanishes
                    # in listings yet names a
                    # different call the same way.
                    raise TypeError(
                        "message tool_call_id must not contain "
                        "orphan combining marks"
                    )
                reasoning_details = message.get("reasoning_details")
                if reasoning_details is not None and (
                    not isinstance(reasoning_details, list)
                    or any(
                        not isinstance(detail, dict) or not detail
                        for detail in reasoning_details
                    )
                ):
                    # Reasoning details that are not a list
                    # of non-empty objects cannot be read as
                    # the reply's reasoning state, as
                    # malformed annotations cannot: ignoring
                    # them beside real text scores a reply
                    # whose reasoning state is broken as a
                    # clean answer. A list of detail objects,
                    # an empty list, and a null or omitted
                    # field stay accepted.
                    raise TypeError("message reasoning_details is not a list")
                if isinstance(reasoning_details, list):
                    # Detail objects whose inner fields are
                    # malformed carry reasoning that cannot
                    # be read: a type, identity, format,
                    # signature, name, title, language,
                    # model, author, provider, source or
                    # role that is not
                    # usable text, a
                    # text, summary or data payload that is
                    # not text, or an index that is not a
                    # non-negative integer names a broken
                    # reasoning state, as a malformed
                    # reasoning_details list itself does.
                    # Valid, null and omitted inner fields
                    # and unknown extra fields stay
                    # accepted, as compatible runtimes may
                    # send any of those shapes.
                    for detail in reasoning_details:
                        for text_field in (
                            "type",
                            "id",
                            "format",
                            "signature",
                            "name",
                            "title",
                            "language",
                            "model",
                            "author",
                            "provider",
                            "source",
                            "role",
                        ):
                            value = detail.get(text_field)
                            if value is not None and (
                                not isinstance(value, str)
                                or not value.strip()
                            ):
                                raise TypeError(
                                    "message reasoning_details "
                                    f"{text_field} is not text"
                                )
                            if isinstance(value, str) and (
                                _contains_unassigned_or_private_use(value)
                            ):
                                # A reasoning-detail identity
                                # carrying an unassigned or
                                # private-use character is
                                # non-blank text yet shows as
                                # a box or blank in listings,
                                # so the detail cannot be read
                                # or matched, as message and
                                # citation identities already
                                # refuse it by name. The text,
                                # summary and data payloads
                                # stay untouched.
                                raise TypeError(
                                    "message reasoning_details "
                                    f"{text_field} must not contain "
                                    "unassigned or private-use "
                                    "characters"
                                )
                            if isinstance(value, str) and (
                                _contains_orphan_mark(value)
                            ):
                                # An orphan combining mark in
                                # the reasoning-detail identity
                                # renders on a dotted
                                # placeholder or vanishes in
                                # listings yet names a
                                # different detail the same
                                # way. A mark riding on a
                                # letter stays valid.
                                raise TypeError(
                                    "message reasoning_details "
                                    f"{text_field} must not contain "
                                    "orphan combining marks"
                                )
                        for text_field in ("text", "summary", "data"):
                            value = detail.get(text_field)
                            if value is not None and not isinstance(
                                value, str
                            ):
                                raise TypeError(
                                    "message reasoning_details "
                                    f"{text_field} is not text"
                                )
                        detail_index = detail.get("index")
                        if detail_index is not None and (
                            isinstance(detail_index, bool)
                            or not isinstance(detail_index, int)
                            or detail_index < 0
                        ):
                            raise TypeError(
                                "message reasoning_details index is not an index"
                            )
                thinking = message.get("thinking")
                if thinking is not None and not isinstance(thinking, str):
                    # The thinking alias carries the same
                    # state as reasoning: a value that is not
                    # text beside real content names thinking
                    # nobody can read, and ignoring it would
                    # score the reply as a clean answer. Any
                    # text (even empty), and a null or omitted
                    # field, stay accepted.
                    raise TypeError("message thinking is not text")
                thinking_blocks = message.get("thinking_blocks")
                if thinking_blocks is not None and (
                    not isinstance(thinking_blocks, list)
                    or any(
                        not isinstance(block, dict) or not block
                        for block in thinking_blocks
                    )
                ):
                    # Thinking blocks that are not a list
                    # of non-empty objects cannot be read
                    # as the reply's thinking state, as
                    # malformed reasoning details cannot:
                    # ignoring them beside real text scores
                    # a reply whose thinking state is broken
                    # as a clean answer. A list of block
                    # objects, an empty list, and a null or
                    # omitted field stay accepted.
                    raise TypeError("message thinking_blocks is not a list")
                if isinstance(thinking_blocks, list):
                    # Block objects whose inner fields are
                    # malformed carry thinking that cannot
                    # be read: a type, id, signature, name,
                    # title, format, language, author,
                    # provider, source or role that is
                    # not usable text, or a thinking or
                    # data payload that is not text, names
                    # a broken thinking state, as a
                    # malformed thinking_blocks list itself
                    # does. Valid, null and omitted inner
                    # fields and unknown extra fields stay
                    # accepted, as compatible runtimes may
                    # send any of those shapes.
                    for block in thinking_blocks:
                        for text_field in ("type", "id", "signature", "name", "title", "format", "language", "author", "provider", "source", "role"):
                            value = block.get(text_field)
                            if value is not None and (
                                not isinstance(value, str)
                                or not value.strip()
                            ):
                                raise TypeError(
                                    "message thinking_blocks "
                                    f"{text_field} is not text"
                                )
                            if isinstance(value, str) and (
                                _contains_unassigned_or_private_use(value)
                            ):
                                # A thinking-block identity
                                # carrying an unassigned or
                                # private-use character is
                                # non-blank text yet shows as
                                # a box or blank in listings,
                                # so the block cannot be read
                                # or matched, as reasoning-
                                # detail identities already
                                # refuse it by name. The
                                # thinking and data payloads
                                # stay untouched.
                                raise TypeError(
                                    "message thinking_blocks "
                                    f"{text_field} must not contain "
                                    "unassigned or private-use "
                                    "characters"
                                )
                            if isinstance(value, str) and (
                                _contains_orphan_mark(value)
                            ):
                                # An orphan combining mark in
                                # the thinking-block identity
                                # renders on a dotted
                                # placeholder or vanishes in
                                # listings yet names a
                                # different block the same
                                # way. A mark riding on a
                                # letter stays valid.
                                raise TypeError(
                                    "message thinking_blocks "
                                    f"{text_field} must not contain "
                                    "orphan combining marks"
                                )
                        for text_field in ("thinking", "data"):
                            value = block.get(text_field)
                            if value is not None and not isinstance(
                                value, str
                            ):
                                raise TypeError(
                                    "message thinking_blocks "
                                    f"{text_field} is not text"
                                )
                        block_index = block.get("index")
                        if block_index is not None and (
                            isinstance(block_index, bool)
                            or not isinstance(block_index, int)
                            or block_index < 0
                        ):
                            # A block index that is not a
                            # non-negative integer (text
                            # carrying an unassigned,
                            # private-use or orphan mark
                            # included) names no place in
                            # the thinking order, so the
                            # block cannot be read or
                            # matched, as a reasoning-
                            # detail index already refuses
                            # it by name. A real index and
                            # a null or omitted field stay
                            # accepted, and the thinking
                            # payload stays untouched.
                            raise TypeError(
                                "message thinking_blocks index "
                                "is not an index"
                            )
            content = message["content"]
            if isinstance(content, str):
                if not content.strip():
                    # Blank string content carries no
                    # answer, exactly as a content list
                    # with no text part does: returning it
                    # scores a broken response shape as an
                    # ordinary empty answer instead of
                    # naming it. Padded real text is
                    # returned untouched.
                    raise TypeError("message content is blank")
                return content
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict):
                        # A part that is not an object is a
                        # broken response shape: dropping it
                        # beside real text would score a
                        # partial reply as the full answer.
                        raise TypeError("message content part is not an object")
                    part_type = part.get("type")
                    if not isinstance(part_type, str) or not part_type.strip():
                        # A part with no usable type names no
                        # modality at all: dropping it beside
                        # real text would score a partial
                        # reply as the full answer, exactly
                        # as dropping a non-object part
                        # would. A named non-text modality
                        # part stays ignored beside text.
                        raise TypeError("message content part has no type")
                    if part.get("type") == "refusal":
                        part_refusal = part.get("refusal")
                        if isinstance(part_refusal, str) and part_refusal.strip():
                            # A refusal part carries no answer
                            # even beside text, as a refusal
                            # field does: dropping it would
                            # score the refusal as an ordinary
                            # response instead of naming it.
                            # The refusal text is not echoed.
                            raise RuntimeError(
                                "Model endpoint returned a refusal"
                            )
                        if not isinstance(part_refusal, str):
                            raise TypeError(
                                "message content refusal part is not text"
                            )
                        continue
                    if part.get("type") in ("text", "output_text"):
                        # Compatible endpoints also spell an
                        # answer text part output_text:
                        # ignoring it dropped that text beside
                        # a text part (scoring a partial reply
                        # as complete) and failed a reply made
                        # only of such parts as having no text.
                        if not isinstance(part.get("text"), str):
                            # A text part without text is
                            # malformed, not empty: dropping
                            # it beside real text would score
                            # a partial reply as complete.
                            raise TypeError(
                                "message content text part is not text"
                            )
                        part_annotations = part.get("annotations")
                        if part_annotations is not None and (
                            not isinstance(part_annotations, list)
                            or any(
                                not isinstance(annotation, dict)
                                or not annotation
                                for annotation in part_annotations
                            )
                        ):
                            # A text part whose annotations
                            # are not a list of non-empty
                            # objects carries citations that
                            # cannot be read, as a malformed
                            # message annotations field does:
                            # keeping its text would score a
                            # reply whose citation state is
                            # broken as a clean answer. A list
                            # of annotation objects, an empty
                            # list, and a null or omitted field
                            # stay accepted.
                            raise TypeError(
                                "message content part annotations are not a list"
                            )
                        _validate_annotation_inner_fields(
                            part_annotations, "message content part"
                        )
                        parts.append(part["text"])
                    else:
                        _validate_media_part_inner_fields(part)
                    # Other part types (image and similar
                    # modalities) carry no answer text and
                    # stay ignored beside the text parts.
                joined = "".join(parts)
                if not joined.strip():
                    # A content list with no text part, or
                    # only blank text parts, carries no
                    # answer: returning the blank string
                    # would score it as an ordinary wrong
                    # answer instead of naming the broken
                    # response shape, as blank string
                    # content already fails.
                    raise TypeError("message content has no text part")
                return joined
            raise TypeError("message content is not text")
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Endpoint returned an unexpected chat-completions response") from exc


def evaluate(
    cases: list[EvalCase],
    client: OpenAICompatibleClient,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("At least one evaluation case is required")
    # A plain callable or other object without a
    # complete method is a caller error: calling
    # .complete on one leaks an AttributeError from
    # inside the scoring loop instead of failing
    # cleanly before any case runs.
    if not callable(getattr(client, "complete", None)):
        raise ValueError("Client must provide a complete method")
    model_name = getattr(client, "model", None)
    if isinstance(model_name, str) and any(
        unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in model_name
    ):
        # A duck-typed client bypasses the endpoint
        # client's identity checks: a model name
        # carrying an invisible character would file
        # the report under a spelling that impersonates
        # the clean model name, so it fails here as
        # the client rejects the same name.
        raise ValueError("Client model name must not contain invisible characters")
    if isinstance(model_name, str) and any(
        char.isspace() and char != " " for char in model_name
    ):
        # A space separator that is not a plain space
        # reads as a space in listings yet names a
        # different model, so it files the results
        # under a name nobody can match to the
        # endpoint. The report folds it to a plain
        # space, which would hide the difference
        # entirely, while the endpoint client rejects
        # every whitespace character in a model name:
        # it fails here as the client rejects the same
        # name. A plain space stays accepted and
        # folded, as padded and double-spaced
        # spellings already are in the report.
        raise ValueError(
            "Client model name must not contain whitespace impersonator characters"
        )
    if isinstance(model_name, str) and any(
        _is_blank_rendering(char) for char in model_name
    ):
        # A blank-rendering character in the model name
        # shows as nothing in the report yet files the
        # results under a different model, so it fails
        # here the same way.
        raise ValueError("Client model name must not contain blank-rendering characters")
    if isinstance(model_name, str) and _contains_unassigned_or_private_use(model_name):
        # An unassigned or private-use character in
        # the model name shows as a box or blank in
        # the report yet files the results under a
        # different model, so it fails here the same
        # way, as the endpoint client now rejects it.
        raise ValueError(
            "Client model name must not contain unassigned or "
            "private-use characters"
        )
    if isinstance(model_name, str) and _contains_orphan_mark(model_name):
        # An orphan combining mark in the model name
        # renders on a dotted placeholder or vanishes
        # in the report yet files the results under a
        # different model the same way.
        raise ValueError(
            "Client model name must not contain orphan combining marks"
        )
    if isinstance(model_name, str) and any(
        char in _CYRILLIC_LOOKALIKE_LETTERS for char in model_name
    ):
        # A Cyrillic lookalike letter in the model name
        # reads as the Latin letter or digit it resembles
        # in the report yet files the results under a
        # different model, so it fails here the same way.
        raise ValueError("Client model name must not contain Cyrillic lookalike impersonator characters")
    if isinstance(model_name, str) and any(
        char in _GREEK_LOOKALIKE_LETTERS for char in model_name
    ):
        # A Greek lookalike letter in the model name
        # reads as the Latin letter it resembles in the
        # report yet files the results under a different
        # model, so it fails here the same way.
        raise ValueError("Client model name must not contain Greek lookalike impersonator characters")
    if isinstance(model_name, str) and _contains_fullwidth(model_name):
        # A fullwidth letter or digit in the model
        # name reads as the ASCII spelling in the
        # report yet files the results under a
        # different model, so it fails here the same
        # way.
        raise ValueError("Client model name must not contain fullwidth impersonator characters")
    if isinstance(model_name, str):
        family = _compatibility_impostor_family(model_name)
        if family is not None:
            # A compatibility-folding form in the
            # model name reads as the plain spelling
            # in the report yet files the results
            # under a different model, so it fails
            # here the same way.
            raise ValueError(f"Client model name must not contain {family} impersonator characters")
        family = _lookalike_letter_family(model_name)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"Client model name must not contain {family} impersonator characters"
            )
    if isinstance(model_name, str) and _contains_dot_impostor(model_name):
        # A dot-shaped character in the model name
        # reads as the dot separator in the report
        # yet files the results under a different
        # model, so it fails here the same way as a
        # decomposed spelling does.
        raise ValueError("Client model name must not contain dot impersonator characters")
    if isinstance(model_name, str) and _contains_slash_impostor(model_name):
        # A slash-shaped character in the model name
        # reads as the path separator in the report
        # yet files the results under a different
        # model, so it fails here the same way as a
        # dot impostor does.
        raise ValueError("Client model name must not contain slash impersonator characters")
    if isinstance(model_name, str) and _contains_dash_impostor(model_name):
        # A dash-shaped character in the model name
        # reads as the hyphen separator in the report
        # yet files the results under a different
        # model, so it fails here the same way as a
        # slash impostor does.
        raise ValueError("Client model name must not contain dash impersonator characters")
    if isinstance(model_name, str) and _contains_underscore_impostor(model_name):
        # A non-ASCII underscore reads as the
        # separator underscore in listings yet
        # compares as a different identity, so it
        # impersonates the underscored spelling
        # the same way a dash impostor does.
        raise ValueError("Client model name must not contain underscore impersonator characters")
    if isinstance(model_name, str) and _contains_quote_impostor(model_name):
        # A typographic quote reads as the quote
        # character in listings yet compares as a
        # different identity, so it impersonates
        # the quoted spelling the same way an
        # underscore impostor does.
        raise ValueError("Client model name must not contain quote impersonator characters")
    if isinstance(model_name, str) and _contains_asterisk_impostor(model_name):
        # An asterisk-shaped symbol reads as the glob
        # wildcard in listings yet compares as a
        # different identity, so it impersonates the
        # wildcard spelling the same way a quote
        # impostor does.
        raise ValueError("Client model name must not contain asterisk impersonator characters")
    if isinstance(model_name, str) and _contains_parenthesis_impostor(model_name):
        # A parenthesis-shaped ornament reads as the grouping
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # grouped spelling the same way an asterisk
        # impostor does.
        raise ValueError("Client model name must not contain parenthesis impersonator characters")
    if isinstance(model_name, str) and _contains_bracket_impostor(model_name):
        # A bracket-shaped ornament reads as the grouping
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # grouped spelling the same way a parenthesis
        # impostor does.
        raise ValueError("Client model name must not contain bracket impersonator characters")
    if isinstance(model_name, str) and _contains_brace_impostor(model_name):
        # A brace-shaped ornament reads as the expansion
        # character in listings yet compares as a
        # different identity, so it impersonates the
        # expanded spelling the same way a bracket
        # impostor does.
        raise ValueError("Client model name must not contain brace impersonator characters")
    if isinstance(model_name, str) and _contains_angle_impostor(model_name):
        # An angle-shaped ornament reads as the redirection
        # bracket in listings yet compares as a
        # different identity, so it impersonates the
        # redirected spelling the same way a brace
        # impostor does.
        raise ValueError("Client model name must not contain angle impersonator characters")
    if isinstance(model_name, str) and _contains_colon_impostor(model_name):
        # A colon-shaped character in the model name reads as the port
        # separator in the report yet files the results under a
        # different model, so it fails here the same way as an angle
        # impostor does.
        raise ValueError("Client model name must not contain colon impersonator characters")
    if isinstance(model_name, str) and _contains_semicolon_impostor(model_name):
        # A semicolon-shaped character in the model name reads as the
        # parameter separator in the report yet files the results
        # under a different model, so it fails here the same way as
        # a colon impostor does.
        raise ValueError("Client model name must not contain semicolon impersonator characters")
    if isinstance(model_name, str) and _contains_comma_impostor(model_name):
        # A comma-shaped character in the model name reads as the list
        # separator in the report yet files the results under a
        # different model, so it fails here the same way as an angle
        # impostor does.
        raise ValueError("Client model name must not contain comma impersonator characters")
    if isinstance(model_name, str) and _contains_pipe_impostor(model_name):
        # A pipe-shaped character in the model name reads as the shell
        # pipe separator in the report yet files the results under a
        # different model, so it fails here the same way as an angle
        # impostor does.
        raise ValueError("Client model name must not contain pipe impersonator characters")
    if isinstance(model_name, str) and _contains_tilde_impostor(model_name):
        # A tilde-shaped character in the model name reads as the home
        # directory marker in the report yet files the results under a
        # different model, so it fails here the same way as a pipe
        # impostor does.
        raise ValueError("Client model name must not contain tilde impersonator characters")
    if isinstance(model_name, str) and _contains_caret_impostor(model_name):
        # A caret-shaped character in the model name reads as the
        # pattern anchor in the report yet files the results under a
        # different model, so it fails here the same way as a tilde
        # impostor does.
        raise ValueError("Client model name must not contain caret impersonator characters")
    if isinstance(model_name, str) and _contains_hash_impostor(model_name):
        # A hash-shaped character in the model name reads as the
        # fragment marker in the report yet files the results under a
        # different model, so it fails here the same way as a caret
        # impostor does.
        raise ValueError("Client model name must not contain hash impersonator characters")
    if isinstance(model_name, str) and _contains_ampersand_impostor(model_name):
        # An ampersand-shaped character in the model name reads as the
        # query separator in the report yet files the results under a
        # different model, so it fails here the same way as a hash
        # impostor does.
        raise ValueError("Client model name must not contain ampersand impersonator characters")
    if isinstance(model_name, str) and _contains_question_impostor(model_name):
        # A question-shaped character in the model name reads as the
        # query marker in the report yet files the results under a
        # different model, so it fails here the same way as an ampersand
        # impostor does.
        raise ValueError("Client model name must not contain question impersonator characters")
    if isinstance(model_name, str) and _contains_exclamation_impostor(model_name):
        # An exclamation-shaped character in the model name reads as the
        # history expansion mark in the report yet files the results
        # under a different model, so it fails here the same way as a
        # question impostor does.
        raise ValueError("Client model name must not contain exclamation impersonator characters")
    if isinstance(model_name, str) and _contains_plus_impostor(model_name):
        # A plus-shaped character in the model name reads as the joining
        # mark in the report yet files the results under a different
        # model, so it fails here the same way as an exclamation
        # impostor does.
        raise ValueError("Client model name must not contain plus impersonator characters")
    if isinstance(model_name, str) and _contains_cross_impostor(model_name):
        # A cross-shaped character in the model name reads as the letter
        # x joining mark in the report yet files the results under a
        # different model, so it fails here the same way as a plus
        # impostor does.
        raise ValueError("Client model name must not contain cross impersonator characters")
    if isinstance(model_name, str) and _contains_division_impostor(model_name):
        # A division-shaped character in the model name reads as the
        # slash separator in the report yet files the results under a
        # different model, so it fails here the same way as a cross
        # impostor does.
        raise ValueError("Client model name must not contain division impersonator characters")
    if isinstance(model_name, str) and _contains_grave_impostor(model_name):
        # A grave-shaped character in the model name reads as the shell
        # substitution backtick in the report yet files the results
        # under a different model, so it fails here the same way as a
        # division impostor does.
        raise ValueError("Client model name must not contain grave impersonator characters")
    if isinstance(model_name, str) and _contains_dollar_impostor(model_name):
        # A dollar-shaped character in the model name reads as the
        # currency marker in the report yet files the results under a
        # different model, so it fails here the same way as a grave
        # impostor does.
        raise ValueError("Client model name must not contain dollar impersonator characters")
    if isinstance(model_name, str) and _contains_percent_impostor(model_name):
        # A percent-shaped character in the model name reads as the
        # format marker in the report yet files the results under a
        # different model, so it fails here the same way as a dollar
        # impostor does.
        raise ValueError("Client model name must not contain percent impersonator characters")
    if isinstance(model_name, str) and _contains_equals_impostor(model_name):
        # An equals-shaped character in the model name reads as the
        # assignment separator in the report yet files the results under
        # a different model, so it fails here the same way as a percent
        # impostor does.
        raise ValueError("Client model name must not contain equals impersonator characters")
    if isinstance(model_name, str) and _contains_at_impostor(model_name):
        # An at-sign-shaped character in the model name reads as the
        # mention marker in the report yet files the results under a
        # different model, so it fails here the same way as an equals
        # impostor does.
        raise ValueError("Client model name must not contain at-sign impersonator characters")
    if isinstance(model_name, str) and _contains_backslash_impostor(model_name):
        # A backslash-shaped character in the model name reads as the
        # path separator in the report yet files the results under a
        # different model, so it fails here the same way as an at-sign
        # impostor does.
        raise ValueError("Client model name must not contain backslash impersonator characters")

    if isinstance(model_name, str) and _contains_decomposed(model_name):
        # A decomposed spelling in the model name
        # reads as the composed spelling in the
        # report yet files the results under a
        # different model, so it fails here the
        # same way as a grave impostor does.
        raise ValueError("Client model name must not contain decomposed impersonator characters")
    if not isinstance(model_name, str) or not model_name.strip():
        # The report names the model that produced
        # every output: a client without a usable
        # model name would crash on the report after
        # every case already ran, or file its results
        # under a name nobody can review. Fail before
        # any case runs, as with a missing complete
        # method.
        raise ValueError("Client must provide a model name")
    unique_cases, dedup = dedupe_cases(cases)
    # Validate the baseline before any case runs: a
    # malformed baseline is only read while building
    # the accuracy report, so discovering it there
    # would spend every endpoint call on a run whose
    # report then fails, as a client without a model
    # name is rejected before any case runs above.
    _baseline_accuracies(baseline)
    results = []
    records = []
    failures: list[BaseException] = []
    for case in unique_cases:
        # One case failing must not abort the whole
        # run: a client that raises or returns a
        # non-string on one prompt scores zero for
        # that case and the failure is named, so the
        # remaining cases still measure instead of
        # losing every result to one broken prompt,
        # as one responder failing on one prompt does
        # in the dialogue cross-check.
        failure = None
        try:
            output = client.complete(case.prompt)
            scored = score_output(output, case.expected_contains)
        except Exception as exc:  # noqa: BLE001 - client boundary
            output = ""
            scored = {
                "score": 0.0,
                "matched": [],
                "missing": list(case.expected_contains),
            }
            failure = type(exc).__name__
            failures.append(exc)
        result = {"id": case.case_id, "intent": case.intent, **scored, "output": output}
        if failure is not None:
            result["failure"] = failure
        results.append(result)
        # Decide correctness on raw coverage, not the
        # rounded score: a case missing one of 20,000
        # phrases reports score 1.0 after rounding, but
        # it did not cover every expectation. State it
        # as the correct flag, not as a predicted label:
        # an intent itself named "incorrect" would match
        # the failure label and count a case that covered
        # nothing as correct.
        # Carry raw coverage into the accuracy record,
        # not the rounded report score: the rounded 1.0
        # beside correct=False states two verdicts, and
        # the accuracy report rejects a flag that
        # contradicts its score.
        # Keep coverage as an exact fraction, as the
        # dialogue cross-check does: a float quotient
        # states 1/3 as 0.3333333333333333, and the
        # accuracy report would average that decimal
        # instead of the coverage the case measured.
        raw_score = Fraction(
            len(scored["matched"]),
            len(scored["matched"]) + len(scored["missing"]),
        )
        records.append(
            {
                "expected_intent": case.intent,
                "correct": not scored["missing"],
                "score": raw_score,
            }
        )
    if len(failures) == len(unique_cases):
        # Every case failed at the client boundary, so
        # the endpoint produced nothing to measure: a
        # report of all-zero coverage would present a
        # broken endpoint as a model that answered
        # nothing, so the run fails with the first
        # client error instead, as before, while a
        # run where some cases answered still reports.
        raise failures[0]
    # Average the raw coverage, not the rounded
    # per-case scores: each reported score rounds to
    # four places, so averaging the rounded values
    # can move the reported average across a rounding
    # boundary the raw coverage never crosses, as
    # with the consensus average in the cross-check.
    # Sum exact coverage fractions: float quotients
    # accumulate rounding error, so an exact average
    # of 0.10625 can read as 0.10625000000000001 and
    # round to 0.1063 instead of 0.1062.
    average = sum(
        (
            Fraction(
                len(item["matched"]),
                len(item["matched"]) + len(item["missing"]),
            )
            for item in results
        ),
        Fraction(0),
    ) / len(results)
    accuracy = accuracy_report(records, baseline=baseline)
    report = {
        # Name the model in its folded form, as the
        # loader stores intents: a duck-typed client
        # carrying padded or double-spaced spelling
        # would otherwise file the report under a
        # name no reader can match to the endpoint.
        "model": " ".join(model_name.split()),
        "case_count": len(results),
        "average_score": round(float(average), 4),
        "dedup": dedup,
        "accuracy": accuracy,
        "results": results,
        "notice": "Heuristic keyword coverage is not a complete measure of correctness, reasoning, safety or human-like understanding.",
    }
    report["compact"] = compact_report({**accuracy, "average_score": report["average_score"], "case_count": len(results), "dedup": dedup})
    return report
