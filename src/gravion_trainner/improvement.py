from __future__ import annotations

import hashlib
import json
import os
import math
import re
import stat
import unicodedata
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from .evaluator import EvalCase, dedupe_cases, score_output

MAX_MISTAKE_BYTES = 5 * 1024 * 1024
MAX_MISTAKE_LINE_BYTES = 1024 * 1024
MAX_MISTAKES = 10_000


_FIELD_ALIASES = {
    "prompt": ("prompt",),
    "rejected": ("rejected", "rejected_output", "rejected_response"),
    "corrected": ("corrected", "corrected_output", "corrected_response"),
}
# Only fields that name the route are route
# aliases: a project log also carries a model
# id naming the model and an expected route
# naming the routing decision, and neither
# names the route, so treating them as
# aliases rejects every record whose model
# or routing decision differs from its
# module instead of loading the log.
_ROUTE_FIELDS = ("route", "module", "expected_intent")


def _is_blank_rendering(char: str) -> bool:
    # Variation selectors, the combining grapheme
    # joiner and filler letters render as nothing
    # (or only restyle a neighbour) yet carry mark
    # or letter categories, so the invisible
    # category checks below never see them: an
    # identity carrying one shows as the clean
    # spelling in listings while folding to a
    # different key, as project identities already
    # reject them.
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
    # different identity, as case identities
    # already reject it by name.
    return any(
        unicodedata.category(char) in ("Cn", "Co") for char in value
    )


def _contains_orphan_mark(value: str) -> bool:
    # A combining mark with no letter or digit
    # before it has nothing to combine with, so
    # it renders on a dotted placeholder or
    # vanishes in listings while comparing as a
    # different identity. A mark riding on a
    # letter stays valid, as case identities
    # already judge it.
    return any(
        unicodedata.category(char).startswith("M")
        and (index == 0 or value[index - 1] in "-_ .")
        for index, char in enumerate(value)
    )


def _has_visible_text(value: str) -> bool:
    # Whitespace is not the only blank spelling: an
    # invisible-only or blank-rendering-only mistake
    # field passed strip() and trained toward (or
    # asked) nothing, as an invisible-only expected
    # phrase already fails in scoring. Invisible
    # characters beside visible text stay: joiners
    # carry real spelling in many scripts.
    return any(
        not char.isspace()
        and unicodedata.category(char)
        not in ("Cc", "Cf", "Cs", "Zl", "Zp")
        and not _is_blank_rendering(char)
        for char in value
    )


# Cyrillic letters that read as the Latin
# letter or digit they resemble in listings
# yet compare as a different route, so a
# mistake route carrying one impersonates
# the clean spelling instead of naming one
# route. Only the letters that look like
# Latin letters or digits are listed; other
# Cyrillic letters stay valid.
_CYRILLIC_LOOKALIKE_LETTERS = (
    "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
    "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
    "\u0455\u0456\u0458\u04bb\u0501"
)

# Greek letters that read as the Latin
# letter they resemble in listings yet
# compare as a different route, so a mistake
# route carrying one impersonates the clean
# spelling instead of naming one route. Only
# the letters that look like Latin letters
# are listed; other Greek letters stay valid.
_GREEK_LOOKALIKE_LETTERS = (
    "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"
    "\u03b1\u03b3\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c0\u03c1\u03c4\u03c5\u03c7\u03c9"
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
    # stop reads as the dot separator in listings
    # yet compares as a different route, so it
    # impersonates the dotted spelling the same
    # way a fullwidth letter does.
    return any(char in "\u2024\u3002\ufe52\uff0e\uff61" for char in value)


def _contains_slash_impostor(value: str) -> bool:
    # A fullwidth solidus, fraction or division
    # slash, box-drawing diagonal or slash operator
    # reads as the slash separator in listings yet
    # compares as a different route, so it
    # impersonates the slashed spelling the same
    # way a dot impostor does.
    return any(
        char in "\uff0f\u2044\u2215\u2571\u2572\u29f5\u29f6\u29f7\u29f8"
        for char in value
    )


def _contains_dash_impostor(value: str) -> bool:
    # Any dash punctuation other than the ASCII
    # hyphen-minus reads as the hyphen separator
    # in listings yet compares as a different
    # route, so it impersonates the hyphenated
    # spelling the same way a slash impostor
    # does: hyphen, non-breaking hyphen, figure
    # dash, en dash, em dash, horizontal bar,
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
    # A colon-shaped character reads as the colon
    # separator in listings yet compares as a different
    # route, so it impersonates the colon spelling the
    # same way an angle impostor does. Only the
    # fullwidth, ratio, Armenian full stop and vertical
    # forms are listed; the modifier-letter and small-form
    # colons are already named by the lookalike and
    # compatibility checks, and the ASCII colon stays
    # valid.
    return any(
        char in "\uff1a\u2236\u0589\ufe13"
        for char in value
    )


def _contains_semicolon_impostor(value: str) -> bool:
    # A semicolon-shaped character reads as the
    # parameter separator in listings yet compares as a
    # different route, so it impersonates the
    # semicolon spelling the same way a colon impostor
    # does. Only the fullwidth, Arabic, Ethiopic,
    # reversed, APL and turned forms are listed; the
    # ASCII semicolon stays valid.
    return any(
        char in "\uff1b\u061b\u1364\u204f\u236e\u2e35"
        for char in value
    )


def _contains_comma_impostor(value: str) -> bool:
    # A comma-shaped character reads as the list
    # separator in listings yet compares as a different
    # route, so it impersonates the comma spelling the
    # same way a semicolon impostor does. Only the
    # fullwidth, ideographic, Arabic, halfwidth
    # ideographic, turned and raised forms are listed;
    # the small-form commas are already named by the
    # compatibility check and the single low-9 quote by
    # the quote check, the vertical presentation forms
    # are vertical variants rather than comma shapes in
    # listings, and the ASCII comma stays valid.
    return any(
        char in "\uff0c\u3001\u060c\uff64\u2e32\u2e34"
        for char in value
    )


def _contains_pipe_impostor(value: str) -> bool:
    # A pipe-shaped character reads as the shell pipe separator in
    # listings yet compares as a different identity, so it
    # impersonates the piped spelling the same way a comma impostor
    # does. Only the fullwidth, divides, double vertical line, light
    # vertical bar, left vertical box line, dental click and modifier-
    # letter vertical line forms are listed; the ASCII pipe stays
    # valid.
    return any(
        char in "\uff5c\u2223\u2016\u2758\u23b8\u01c0\u02c8\u02cc"
        for char in value
    )


def _contains_tilde_impostor(value: str) -> bool:
    # A tilde-shaped character reads as the home directory marker in
    # listings yet compares as a different identity, so it
    # impersonates the tilded spelling the same way a pipe impostor
    # does. Only the fullwidth, tilde operator, reversed tilde, wavy
    # overline and combining tilde forms are listed; the modifier-
    # letter tilde is already named by the lookalike check, and the
    # ASCII tilde stays valid.
    return any(
        char in "\uff5e\u223c\u223d\ufe4b\u0303"
        for char in value
    )


def _contains_caret_impostor(value: str) -> bool:
    # A caret-shaped character reads as the pattern anchor in listings
    # yet compares as a different identity, so it impersonates the
    # anchored spelling the same way a tilde impostor does. Only the
    # fullwidth, caret and up arrowhead forms are listed; the
    # modifier-letter carets are already named by the lookalike check,
    # and the ASCII caret stays valid.
    return any(
        char in "\uff3e\u2038\u2303"
        for char in value
    )


def _contains_hash_impostor(value: str) -> bool:
    # A hash-shaped character reads as the fragment marker in listings
    # yet compares as a different identity, so it impersonates the
    # hashed spelling the same way a caret impostor does. Only the
    # fullwidth, music sharp and viewdata square forms are listed; the
    # ASCII hash stays valid.
    return any(
        char in "\uff03\u266f\u2317"
        for char in value
    )


def _contains_ampersand_impostor(value: str) -> bool:
    # An ampersand-shaped character reads as the query separator in
    # listings yet compares as a different identity, so it
    # impersonates the joined spelling the same way a hash impostor
    # does. Only the fullwidth, Tironian et and turned ampersand forms
    # are listed; the ASCII ampersand stays valid.
    return any(
        char in "\uff06\u204a\u214b"
        for char in value
    )


def _contains_question_impostor(value: str) -> bool:
    # A question-shaped character reads as the query marker in
    # listings yet compares as a different identity, so it
    # impersonates the questioned spelling the same way an ampersand
    # impostor does. Only the fullwidth, inverted, double, question-
    # exclamation and interrobang forms are listed; the small form is
    # already named by the compatibility check, and the ASCII question
    # mark stays valid.
    return any(
        char in "\uff1f\u00bf\u2047\u2048\u203d"
        for char in value
    )


def _contains_exclamation_impostor(value: str) -> bool:
    # An exclamation-shaped character reads as the history expansion
    # mark in listings yet compares as a different identity, so it
    # impersonates the exclaimed spelling the same way a question
    # impostor does. Only the fullwidth, inverted, double and
    # exclamation-question forms are listed; the small form is already
    # named by the compatibility check, and the ASCII exclamation mark
    # stays valid.
    return any(
        char in "\uff01\u00a1\u203c\u2049"
        for char in value
    )


def _contains_plus_impostor(value: str) -> bool:
    # A plus-shaped character reads as the joining mark in listings
    # yet compares as a different identity, so it impersonates the
    # joined spelling the same way an exclamation impostor does. Only
    # the fullwidth, squared, heavy, heavy Greek cross and open centre
    # cross forms are listed; the superscript plus is already named by
    # the compatibility check, and the ASCII plus stays valid.
    return any(
        char in "\uff0b\u229e\u2795\u271a\u271b"
        for char in value
    )


def _contains_cross_impostor(value: str) -> bool:
    # A cross-shaped character reads as the letter x joining mark in
    # listings yet compares as a different identity, so it
    # impersonates the crossed spelling the same way a plus impostor
    # does. Only the multiplication sign, multiplication x, heavy
    # multiplication x, ballot x, heavy ballot x, vector or cross
    # product, heavy open centre cross and cross of Jerusalem forms
    # are listed; the heavy Greek cross and open centre cross are
    # already named as pluses, and the ASCII letter x stays valid.
    return any(
        char in "\u00d7\u2715\u2716\u2717\u2718\u2a2f\u271c\u2629"
        for char in value
    )


def _contains_division_impostor(value: str) -> bool:
    # A division-shaped character reads as the slash separator in
    # listings yet compares as a different identity, so it
    # impersonates the divided spelling the same way a cross impostor
    # does. Only the division sign and long division forms are listed;
    # the fullwidth solidus and division slash are already named by
    # the slash check, and the ASCII slash stays valid.
    return any(
        char in "\u00f7\u27cc"
        for char in value
    )


def _contains_grave_impostor(value: str) -> bool:
    # A grave-shaped character reads as the shell substitution
    # backtick in listings yet compares as a different identity, so it
    # impersonates the quoted spelling the same way a division
    # impostor does. Only the fullwidth and reversed prime forms are
    # listed; the modifier-letter grave accents are already named by
    # the lookalike check, and the ASCII backtick stays valid.
    return any(
        char in "\uff40\u2035"
        for char in value
    )


def _contains_dollar_impostor(value: str) -> bool:
    # A dollar-shaped character reads as the currency
    # marker in listings yet compares as a different
    # identity, so it impersonates the dollar spelling
    # the same way a grave impostor does. Only the
    # fullwidth form is listed; the small dollar is
    # already named by the compatibility check, and
    # the ASCII dollar sign stays valid.
    return any(
        char in "\uff04"
        for char in value
    )


def _contains_percent_impostor(value: str) -> bool:
    # A percent-shaped character reads as the format
    # marker in listings yet compares as a different
    # identity, so it impersonates the percent spelling
    # the same way a dollar impostor does. Only the
    # fullwidth, Arabic percent, per mille and per ten
    # thousand forms are listed; the small percent is
    # already named by the compatibility check, and
    # the ASCII percent sign stays valid.
    return any(
        char in "\uff05\u066a\u2030\u2031"
        for char in value
    )


def _contains_equals_impostor(value: str) -> bool:
    # An equals-shaped character reads as the assignment
    # separator in listings yet compares as a different
    # identity, so it impersonates the assigned spelling
    # the same way a percent impostor does. Only the
    # fullwidth, almost equal, identical, double
    # horizontal and double-colon-equal and two or three consecutive equals forms are
    # listed; the small equals is already named by the
    # compatibility check, and the ASCII equals sign
    # stays valid.
    return any(
        char in "\uff1d\u2248\u2261\u2550\u2a74\u2a75\u2a76"
        for char in value
    )


def _contains_at_impostor(value: str) -> bool:
    # An at-shaped character reads as the mention
    # marker in listings yet compares as a different
    # identity, so it impersonates the mentioned spelling
    # the same way an equals impostor does. Only the
    # fullwidth form is listed; the small commercial at
    # is already named by the compatibility check, and
    # the ASCII commercial at stays valid.
    return any(
        char in "\uff20"
        for char in value
    )


def _contains_backslash_impostor(value: str) -> bool:
    # A backslash-shaped character reads as the path
    # separator in listings yet compares as a different
    # identity, so it impersonates the pathed spelling
    # the same way an at-sign impostor does. Only the
    # fullwidth and set minus forms are listed; the small
    # reverse solidus is already named by the
    # compatibility check and the reverse solidus operator
    # and box diagonal by the slash check, and the ASCII
    # backslash stays valid.
    return any(
        char in "\uff3c\u2216"
        for char in value
    )


def _contains_decomposed(value: str) -> bool:
    # A decomposed spelling (a base letter beside
    # its combining mark) renders as the composed
    # spelling in listings yet compares as a
    # different route, so it impersonates the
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


def _aliased_value(raw: dict[str, Any], fields: tuple[str, ...]) -> Any:
    # The aliases name one field: two aliases carrying
    # different values state two outputs (or two routes)
    # for one record, and silently keeping the first
    # would train on a record nobody wrote. Aliases
    # agreeing once case and spacing fold are one value
    # stated twice; a blank alias still falls through
    # to a stated one.
    stated: set[str] = set()
    fallback: Any = None
    chosen: Any = None
    for field in fields:
        if field in raw:
            value = raw[field]
            if value is not None and not isinstance(value, str):
                # A stated alias value that is not a
                # string is malformed, not absent:
                # ignoring it behind a stated string
                # alias would train on a record whose
                # stated output or route vanished, as a
                # non-string dataset intent is rejected
                # at load time.
                raise ValueError(f"{fields[0]} fields must be strings")
            if fallback is None:
                fallback = value
            if isinstance(value, str) and value.strip():
                stated.add(" ".join(unicodedata.normalize("NFC", value).split()).casefold())
                if chosen is None:
                    chosen = value
    if len(stated) > 1:
        raise ValueError(f"{fields[0]} fields disagree")
    return chosen if chosen is not None else fallback


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A JSON object carrying the same key twice keeps only
    # the last value under a plain decode, so an earlier
    # prompt or correction would vanish silently: fail
    # loudly instead of training on a record nobody wrote.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"JSON object repeats key: {key}")
        decoded[key] = value
    return decoded


def load_mistakes(path: str | Path) -> list[dict[str, Any]]:
    """Load mistake records from JSONL.

    Each record needs non-empty ``prompt``, ``rejected`` and ``corrected``
    strings. The Gravion AI log spellings (``rejected_output`` /
    ``corrected_output``, route in ``module``) and the Rasgulla AI
    spellings (``rejected_response`` / ``corrected_response``, route
    in ``expected_intent``) are accepted as aliases, so the project
    mistake logs load without a conversion step. Optional fields:
    ``route`` (string), ``score_before`` and ``score_after`` (numbers
    between 0 and 1).
    """
    if not isinstance(path, (str, os.PathLike)) or not isinstance(
        os.fspath(path), str
    ):
        # A non-path argument is a caller error: name it
        # with the mistake-log verdict instead of leaking
        # a raw TypeError from Path(), as the dataset
        # loader names its non-path argument.
        raise ValueError("Mistake log path must be a string or path")
    mistakes_path = Path(path)
    try:
        # A FIFO stats as size zero, passes the limit
        # and then blocks the read forever: only a
        # regular file can be a mistake log, as with
        # the weights loader. A missing path still
        # fails at stat with the cannot-read verdict.
        info = mistakes_path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"Mistake log is not a regular file: {mistakes_path}"
            )
        if info.st_size > MAX_MISTAKE_BYTES:
            raise ValueError(f"Mistake log exceeds the {MAX_MISTAKE_BYTES}-byte limit")
        lines = mistakes_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read mistake log: {exc}") from exc
    except UnicodeError as exc:
        raise ValueError("Mistake log must be valid UTF-8 JSONL") from exc

    mistakes: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # Mistake lines carry the dataset per-line
        # limit: one record past it is a pathological
        # line, not a mistake to parse and train on,
        # as the dataset and records loaders already
        # reject the same line.
        if len(line.encode("utf-8")) > MAX_MISTAKE_LINE_BYTES:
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
        record: dict[str, Any] = {}
        try:
            aliased = {
                field: _aliased_value(raw, aliases)
                for field, aliases in _FIELD_ALIASES.items()
            }
            route = _aliased_value(raw, _ROUTE_FIELDS)
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: {exc}") from exc
        for field, value in aliased.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Line {line_number} requires a non-empty string field {field}")
            if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
                # A lone surrogate in a mistake field can
                # never be written back to a log or report,
                # as with an expected phrase: name it at
                # load instead of training on text no
                # later write can encode.
                raise ValueError(
                    f"Line {line_number}: {field} must not "
                    "contain lone surrogates"
                )
            if not _has_visible_text(value):
                raise ValueError(
                    f"Line {line_number}: {field} must "
                    "contain visible text"
                )
            record[field] = value.strip()
        if route is None:
            route = "unknown"
        if not isinstance(route, str) or not route.strip():
            raise ValueError(f"Line {line_number}: route must be a non-empty string")
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in route):
            # A route is an identity matched across the
            # fingerprint, the dedupe and the summary:
            # an invisible character splits one route
            # into two groups nobody can tell apart in
            # a listing, as with intent names.
            raise ValueError(
                f"Line {line_number}: route must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in route):
            # A blank-rendering character shows as
            # nothing in listings yet compares as a
            # different route, so it splits one route
            # into two groups the same way an
            # invisible character does.
            raise ValueError(
                f"Line {line_number}: route must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(route):
            # An unassigned or private-use character
            # shows as a box or blank in listings
            # yet compares as a different route, so
            # it splits one route into two groups
            # the same way a blank-rendering
            # character does, as case identities
            # already refuse it by name.
            raise ValueError(
                f"Line {line_number}: route must not contain "
                "unassigned or private-use characters"
            )
        if _contains_orphan_mark(route):
            # An orphan combining mark renders on
            # a placeholder or vanishes in listings
            # yet compares as a different route,
            # so it splits one route into two
            # groups the same way, as case
            # identities already refuse it.
            raise ValueError(
                f"Line {line_number}: route must not contain "
                "orphan combining marks"
            )
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in route):
            # A Cyrillic lookalike letter reads as the
            # Latin letter or digit in listings yet
            # compares as a different route, so it
            # splits one route into two groups the
            # same way.
            raise ValueError(
                f"Line {line_number}: route must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in route):
            # A Greek lookalike letter reads as the
            # Latin letter in listings yet compares
            # as a different route, so it splits one
            # route into two groups the same way.
            raise ValueError(
                f"Line {line_number}: route must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(route):
            # A fullwidth letter or digit reads as the
            # ASCII letter or digit in listings yet
            # compares as a different route, so it
            # splits one route into two groups the
            # same way.
            raise ValueError(
                f"Line {line_number}: route must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(route)
        if family is not None:
            # A compatibility-folding form reads as
            # the plain spelling in listings yet
            # compares as a different route, so it
            # splits one route into two groups the
            # same way.
            raise ValueError(
                f"Line {line_number}: route must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(route)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"Line {line_number}: route must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(route):
            # A dot-shaped character reads as the dot
            # separator in listings yet compares as a
            # different route, so it splits one route
            # into two groups the same way a lookalike
            # letter does.
            raise ValueError(
                f"Line {line_number}: route must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(route):
            # A slash-shaped character reads as the
            # slash separator in listings yet compares
            # as a different route, so it splits one
            # route into two groups the same way a dot
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(route):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet compares
            # as a different route, so it splits one
            # route into two groups the same way a slash
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(route):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(route):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(route):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(route):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(route):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(route):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(route):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(route):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a
            # different route, so it splits one route
            # into two groups the same way an angle
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(route):
            # A semicolon-shaped character reads as the
            # parameter separator in listings yet compares
            # as a different route, so it splits one route
            # into two groups the same way a colon
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(route):
            # A comma-shaped character reads as the list
            # separator in listings yet compares as a
            # different route, so it splits one route
            # into two groups the same way a semicolon
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(route):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a comma impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(route):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(route):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(route):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(route):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(route):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(route):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(route):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(route):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain cross impersonator characters"
            )
        if _contains_division_impostor(route):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain division impersonator characters"
            )
        if _contains_grave_impostor(route):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(route):
            # A dollar-shaped character reads as the currency
            # marker in listings yet compares as a different
            # route, so it splits one route into two groups the
            # same way a grave impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(route):
            # A percent-shaped character reads as the format
            # marker in listings yet compares as a different
            # route, so it splits one route into two groups the
            # same way a dollar impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(route):
            # An equals-shaped character reads as the assignment
            # separator in listings yet compares as a different
            # route, so it splits one route into two groups the
            # same way a percent impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain equals impersonator characters"
            )
        if _contains_at_impostor(route):
            # An at-shaped character reads as the mention
            # marker in listings yet compares as a different
            # route, so it splits one route into two groups the
            # same way an equals impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(route):
            # A backslash-shaped character reads as the path
            # separator in listings yet compares as a different
            # route, so it splits one route into two groups the
            # same way an at-sign impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in route):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # compares as a different route, so it
            # splits one route into two groups the same
            # way a slash impostor does. Plain spaces
            # stay valid: multi-word routes use them.
            raise ValueError(
                f"Line {line_number}: route must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(route):
            # A decomposed spelling renders as the
            # composed spelling in listings yet compares
            # as a different route, so it splits one
            # route into two groups the same way a
            # whitespace impostor does.
            raise ValueError(
                f"Line {line_number}: route must not contain decomposed impersonator characters"
            )
        record["route"] = route.strip()
        for field in ("score_before", "score_after"):
            if field in raw:
                value = raw[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                    raise ValueError(f"Line {line_number}: {field} must be a number between 0 and 1")
                record[field] = float(value)
        if (
            "score_before" in record
            and "score_after" in record
            and record["score_after"] < record["score_before"]
        ):
            # The corrected output is the one training
            # moves toward: a correction scoring below
            # the rejected output states a fix that
            # regressed, and building a preference pair
            # from it would train toward the worse
            # answer.
            raise ValueError(
                f"Line {line_number}: score_after must not be below score_before"
            )
        mistakes.append(record)
        if len(mistakes) > MAX_MISTAKES:
            raise ValueError(f"Mistake log exceeds the {MAX_MISTAKES}-record limit")
    if not mistakes:
        raise ValueError("Mistake log has no records")
    return mistakes


def _mistake_tokens(mistake: dict[str, Any]) -> set[str]:
    # The rejected output is part of the record: two
    # mistakes sharing a prompt and correction but
    # rejecting different outputs carry different
    # preference signal, so their tokens count toward
    # the near-duplicate verdict instead of scoring
    # the pair as identical on prompt and correction
    # alone.
    text = " ".join(
        str(mistake.get(field, "")) for field in ("prompt", "rejected", "corrected")
    )
    # Unicode word characters, not only a-z0-9: a
    # prompt written in a non-Latin script must
    # contribute its words, or near-duplicate scoring
    # sees no tokens and a repeated mistake inflates
    # the training signal.
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def _fold_route_name(value: Any) -> str:
    # Routes match across the fingerprint, the
    # near-duplicate check and the summary, so they
    # fold the way intent names fold across reports:
    # letter case and whitespace runs must not split
    # one route into two, or "web  search" and
    # "web search" dedupe and count as different
    # routes. A blank route names no route and reads
    # as "unknown", as in the summary.
    if value is None:
        return "unknown"
    if isinstance(value, str) and any(
        unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value
    ):
        # The loader rejects a route carrying an
        # invisible character because it splits one
        # route into two indistinguishable groups: a
        # direct caller gets the same verdict instead
        # of a fingerprint, dedupe or summary keyed
        # on a route nobody can name.
        raise ValueError("mistake route must not contain invisible characters")
    if isinstance(value, str) and any(_is_blank_rendering(char) for char in value):
        # The loader rejects a route carrying a
        # blank-rendering character because it splits
        # one route into two indistinguishable groups
        # the same way: a direct caller gets the same
        # verdict instead of a fingerprint, dedupe or
        # summary keyed on a route nobody can name.
        raise ValueError("mistake route must not contain blank-rendering characters")
    if isinstance(value, str) and _contains_unassigned_or_private_use(value):
        # The loader rejects a route carrying an
        # unassigned or private-use character
        # because it splits one route into two
        # indistinguishable groups the same way:
        # a direct caller gets the same verdict
        # instead of a fingerprint, dedupe or
        # summary keyed on a route nobody can
        # read.
        raise ValueError(
            "mistake route must not contain unassigned or "
            "private-use characters"
        )
    if isinstance(value, str) and _contains_orphan_mark(value):
        # The loader rejects a route carrying an
        # orphan combining mark because it
        # splits one route into two
        # indistinguishable groups the same
        # way: a direct caller gets the same
        # verdict instead of a fingerprint,
        # dedupe or summary keyed on a route
        # nobody can name.
        raise ValueError(
            "mistake route must not contain orphan combining marks"
        )
    if isinstance(value, str) and any(
        char in _CYRILLIC_LOOKALIKE_LETTERS for char in value
    ):
        # The loader rejects a route carrying a
        # Cyrillic lookalike letter because it splits
        # one route into two indistinguishable groups
        # the same way: a direct caller gets the same
        # verdict instead of a fingerprint, dedupe or
        # summary keyed on a route nobody can name.
        raise ValueError(
            "mistake route must not contain Cyrillic lookalike impersonator characters"
        )
    if isinstance(value, str) and any(
        char in _GREEK_LOOKALIKE_LETTERS for char in value
    ):
        # The loader rejects a route carrying a Greek
        # lookalike letter because it splits one route
        # into two indistinguishable groups the same
        # way: a direct caller gets the same verdict
        # instead of a fingerprint, dedupe or summary
        # keyed on a route nobody can name.
        raise ValueError(
            "mistake route must not contain Greek lookalike impersonator characters"
        )
    if isinstance(value, str) and _contains_fullwidth(value):
        # The loader rejects a route carrying a
        # fullwidth letter or digit because it splits
        # one route into two indistinguishable groups
        # the same way: a direct caller gets the same
        # verdict instead of a fingerprint, dedupe or
        # summary keyed on a route nobody can name.
        raise ValueError("mistake route must not contain fullwidth impersonator characters")
    if isinstance(value, str):
        family = _compatibility_impostor_family(value)
        if family is not None:
            # The loader rejects a route carrying a
            # compatibility-folding form because it
            # splits one route into two
            # indistinguishable groups the same way:
            # a direct caller gets the same verdict
            # instead of a fingerprint, dedupe or
            # summary keyed on a route nobody can
            # name.
            raise ValueError(f"mistake route must not contain {family} impersonator characters")
        family = _lookalike_letter_family(value)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"mistake route must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(value):
            # The loader rejects a route carrying a
            # dot impostor because it splits one route
            # into two indistinguishable groups the
            # same way: a direct caller gets the same
            # verdict instead of a fingerprint, dedupe
            # or summary keyed on a route nobody can
            # name.
            raise ValueError(
                "mistake route must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(value):
            # The loader rejects a route carrying a
            # slash impostor because it splits one
            # route into two indistinguishable groups
            # the same way: a direct caller gets the
            # same verdict instead of a fingerprint,
            # dedupe or summary keyed on a route nobody
            # can name.
            raise ValueError(
                "mistake route must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(value):
            # The loader rejects a route carrying a
            # dash impostor because it splits one
            # route into two indistinguishable groups
            # the same way: a direct caller gets the
            # same verdict instead of a fingerprint,
            # dedupe or summary keyed on a route nobody
            # can name.
            raise ValueError(
                "mistake route must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(value):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "mistake route must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(value):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "mistake route must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(value):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "mistake route must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(value):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "mistake route must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(value):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "mistake route must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(value):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "mistake route must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(value):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "mistake route must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(value):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a
            # different identity, so it impersonates the
            # colon spelling the same way an angle
            # impostor does.
            raise ValueError(
                "mistake route must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(value):
            # A semicolon-shaped character reads as the
            # parameter separator in listings yet compares
            # as a different identity, so it impersonates
            # the semicolon spelling the same way a colon
            # impostor does.
            raise ValueError(
                "mistake route must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(value):
            # A comma-shaped character reads as the list
            # separator in listings yet compares as a
            # different identity, so it impersonates the
            # comma spelling the same way a semicolon
            # impostor does.
            raise ValueError(
                "mistake route must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(value):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a comma impostor does.
            raise ValueError(
                "mistake route must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(value):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                "mistake route must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(value):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "mistake route must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(value):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "mistake route must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(value):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                "mistake route must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(value):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "mistake route must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(value):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "mistake route must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(value):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "mistake route must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(value):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                "mistake route must not contain cross impersonator characters"
            )
        if _contains_division_impostor(value):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "mistake route must not contain division impersonator characters"
            )
        if _contains_grave_impostor(value):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                "mistake route must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(value):
            # A dollar-shaped character reads as the currency
            # marker in listings yet compares as a different
            # identity, so it impersonates the dollar spelling
            # the same way a grave impostor does.
            raise ValueError(
                "mistake route must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(value):
            # A percent-shaped character reads as the format
            # marker in listings yet compares as a different
            # identity, so it impersonates the percent spelling
            # the same way a dollar impostor does.
            raise ValueError(
                "mistake route must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(value):
            # An equals-shaped character reads as the assignment
            # separator in listings yet compares as a different
            # identity, so it impersonates the assigned spelling
            # the same way a percent impostor does.
            raise ValueError(
                "mistake route must not contain equals impersonator characters"
            )
        if _contains_at_impostor(value):
            # An at-shaped character reads as the mention
            # marker in listings yet compares as a different
            # identity, so it impersonates the mentioned spelling
            # the same way an equals impostor does.
            raise ValueError(
                "mistake route must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(value):
            # A backslash-shaped character reads as the path
            # separator in listings yet compares as a different
            # identity, so it impersonates the pathed spelling
            # the same way an at-sign impostor does.
            raise ValueError(
                "mistake route must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in value):
            # The loader rejects a route carrying a
            # non-plain-space whitespace character
            # because it renders as a plain space yet
            # compares as a different route: a direct
            # caller gets the same verdict instead of
            # a fingerprint, dedupe or summary keyed on
            # a route nobody can name. Plain spaces
            # stay valid: multi-word routes use them.
            raise ValueError(
                "mistake route must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(value):
            # The loader rejects a decomposed route
            # because it renders as the composed
            # spelling yet compares as a different
            # route: a direct caller gets the same
            # verdict instead of a fingerprint, dedupe
            # or summary keyed on a route nobody can
            # name.
            raise ValueError(
                "mistake route must not contain decomposed impersonator characters"
            )
    return " ".join(unicodedata.normalize("NFC", str(value)).split()).casefold() or "unknown"


def _route_display_name(mistake: dict[str, Any]) -> str:
    # A missing, None or blank route names no route and
    # reads as "unknown", as the fingerprint and the
    # summary already read it: stringifying None would
    # file the record under a route literally named
    # "None", and a blank spelling would build a
    # regression case the case dedupe rejects as
    # malformed. A stated route keeps its stripped
    # spelling, as the loader stores it.
    route = mistake.get("route")
    if isinstance(route, str) and route.strip():
        return route.strip()
    return "unknown"


def mistake_fingerprint(mistake: dict[str, Any]) -> str:
    # The fingerprint is public API, so a direct caller
    # gets the dedupe verdicts here too: a non-record
    # leaks an AttributeError off .get, and a
    # non-string prompt or output stringified into the
    # payload fingerprints 123 like "123", merging two
    # different malformed records as exact duplicates.
    # Fail as the caller error it is, as the dedupe
    # rejects the same record before fingerprinting it.
    if not isinstance(mistake, dict):
        raise ValueError("mistake records must be objects")
    for field in ("prompt", "rejected", "corrected"):
        value = mistake.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"mistake {field} must be a non-empty string")
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            # A direct caller bypassing the loader gets
            # the loader's verdict here, as with the
            # route: a lone surrogate trains toward text
            # no log or report write can encode.
            raise ValueError(
                f"mistake {field} must not contain lone surrogates"
            )
        if not _has_visible_text(value):
            raise ValueError(
                f"mistake {field} must contain visible text"
            )
    route = mistake.get("route")
    if route is not None and not isinstance(route, str):
        raise ValueError("mistake route must be a string")
    # Word order carries meaning (30 Nov 2026 cycle): a
    # sorted token set fingerprints "dog bites man" and
    # "man bites dog" alike, so the prompt keeps its
    # token order and repeats.
    # Unicode word characters, as in _mistake_tokens:
    # tokenizing only a-z0-9 drops non-Latin words, so
    # two different prompts would fingerprint alike
    # and one mistake would drop as an exact duplicate
    # of another.
    prompt_tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", str(mistake.get("prompt", ""))).casefold())
    payload = {
        "route": _fold_route_name(mistake.get("route", "unknown")),
        # A prompt with no word tokens at all ("???")
        # tokenizes to the empty string and would
        # fingerprint like every other tokenless prompt,
        # so fall back to the folded raw prompt as case
        # fingerprints do: "???" and "!!!" are different
        # mistakes, not exact duplicates.
        "prompt": " ".join(prompt_tokens)
        or " ".join(unicodedata.normalize("NFC", str(mistake.get("prompt", ""))).split()).casefold(),
        # Internal whitespace runs carry no meaning
        # (30 Nov 2026 cycle): preference pairs already
        # fold them away, so the fingerprint folds them
        # too instead of treating "a  b" and "a b" as
        # different mistakes.
        "rejected": " ".join(unicodedata.normalize("NFC", str(mistake.get("rejected", ""))).split()).casefold(),
        "corrected": " ".join(unicodedata.normalize("NFC", str(mistake.get("corrected", ""))).split()).casefold(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _exact_threshold(value: int | float | Decimal | Fraction) -> Fraction:
    # Decide near-duplicate verdicts on the exact
    # stored threshold, as the case dedupe does:
    # converting to float first can move a threshold
    # across a similarity it exactly misses.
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


def _stored_mistake_score(value: Any) -> Fraction | None:
    # Only a finite stored number in 0..1 states a
    # score: an invalid score is filtered the way the
    # summary filters it, while a valid pair below is
    # judged on its exact value so a correction that
    # regresses by less than float resolution still
    # fails instead of training toward the worse
    # answer.
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Decimal) and not value.is_finite():
        return None
    if not 0 <= value <= 1:
        return None
    if isinstance(value, float):
        return Fraction(Decimal(str(value)))
    if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
        return Fraction(float(value))
    return Fraction(value)


def dedupe_mistakes(
    mistakes: list[dict[str, Any]], near_threshold: float = 0.9
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove exact and near-duplicate mistakes before training or scoring."""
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
    if not isinstance(mistakes, (list, tuple)):
        # A bare string or mapping is not a list of
        # records: iterating it would fingerprint its
        # characters or keys instead of naming the
        # caller error, as with a bare weights path.
        raise ValueError("mistakes must be a list of mistake records")
    kept: list[dict[str, Any]] = []
    # Comparison data for each kept record, computed
    # once when it is kept: recomputing the folded
    # route, token set and bigram set of every kept
    # record for every later candidate made dedupe
    # quadratic in text processing on top of the pair
    # comparisons, so the bundled mistake log took
    # seconds per dedupe and the improve command,
    # which dedupes several times, took over a minute.
    kept_comparisons: list[tuple[str, set[str], set[tuple[str, str]]]] = []
    exact_threshold = _exact_threshold(near_threshold)
    fingerprints: set[str] = set()
    duplicates: list[dict[str, Any]] = []
    for mistake in mistakes:
        # A direct caller bypassing the loader gets the
        # loader's verdicts: a record missing its prompt,
        # rejected or corrected text, or carrying one as
        # a non-string or blank, is malformed input, not
        # a mistake to fingerprint under empty text and
        # crash on later when preference pairs read the
        # missing field.
        if not isinstance(mistake, dict):
            raise ValueError("mistake records must be objects")
        for field in ("prompt", "rejected", "corrected"):
            value = mistake.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"mistake {field} must be a non-empty string")
        route = mistake.get("route")
        if route is not None and not isinstance(route, str):
            # A stated route that is not a string is
            # malformed, not a route to coerce into text:
            # stringifying it would invent a route such
            # as "['x']" and aim training and summaries
            # at a route nobody wrote, as a non-string
            # dataset intent is rejected at load time. A
            # missing or None route still reads as
            # "unknown".
            raise ValueError("mistake route must be a string")
        score_before = _stored_mistake_score(mistake.get("score_before"))
        score_after = _stored_mistake_score(mistake.get("score_after"))
        if score_before is not None and score_after is not None and score_after < score_before:
            # The loader rejects a correction scoring
            # below the rejected output because a
            # preference pair built from it would train
            # toward the worse answer: a direct caller
            # bypassing the loader gets the same verdict
            # before dedupe, pairs or regression cases
            # can carry the regressed correction on.
            raise ValueError("mistake score_after must not be below score_before")
        fingerprint = mistake_fingerprint(mistake)
        if fingerprint in fingerprints:
            duplicates.append({"prompt": mistake.get("prompt", ""), "kind": "exact"})
            continue
        tokens = _mistake_tokens(mistake)
        # Ordered bigrams (30 Nov 2026 cycle): token-set
        # similarity cannot tell a reordered prompt from
        # its original, so near-duplicate scoring uses
        # ordered token pairs and a reorder scores low.
        # Bigrams stay inside their own field, and the
        # rejected output contributes its own: joining
        # the fields would invent boundary pairs no
        # field states, and scoring prompt and
        # correction alone drops a mistake whose only
        # difference is the output it rejects, losing
        # its preference pair.
        def _bigrams(record: dict[str, Any]) -> set[tuple[str, str]]:
            pairs: set[tuple[str, str]] = set()
            for field in ("prompt", "rejected", "corrected"):
                words = re.findall(
                    r"[^\W_]+",
                    unicodedata.normalize(
                        "NFC", str(record.get(field, ""))
                    ).casefold(),
                )
                pairs |= set(zip(words, words[1:]))
            return pairs

        bigrams = _bigrams(mistake)
        # Route padding carries no meaning (30 Nov
        # 2026 cycle): the fingerprint strips the
        # route, so the near-duplicate route check
        # strips it too instead of treating " chat "
        # and "chat" as different routes. The candidate
        # route folds once here, as each kept route
        # folded once when it was kept.
        folded_route = _fold_route_name(mistake.get("route", "unknown"))
        near = False
        for existing_route, existing_tokens, existing_bigrams in kept_comparisons:
            if existing_route != folded_route:
                continue
            # Decide on the exact fraction, report the
            # rounded one: converting the threshold or
            # the similarity to float first can move a
            # similarity across a threshold it exactly
            # misses, as in the case dedupe.
            if bigrams and existing_bigrams:
                similarity = Fraction(len(bigrams & existing_bigrams), len(bigrams | existing_bigrams))
            elif tokens and existing_tokens:
                similarity = Fraction(len(tokens & existing_tokens), len(tokens | existing_tokens))
            else:
                similarity = Fraction(0)
            if tokens and existing_tokens:
                if similarity >= exact_threshold:
                    duplicates.append(
                        {"prompt": mistake.get("prompt", ""), "kind": "near", "similarity": round(float(similarity), 4)}
                    )
                    near = True
                    break
        if near:
            continue
        fingerprints.add(fingerprint)
        kept.append(mistake)
        kept_comparisons.append((folded_route, tokens, bigrams))
    return kept, {"input": len(mistakes), "kept": len(kept), "removed": len(duplicates), "duplicates": duplicates}


def _normalized_output(value: Any) -> str:
    """Fold case and whitespace so cosmetic-only differences
    between rejected and corrected outputs carry no signal."""
    return " ".join(unicodedata.normalize("NFC", str(value)).split()).casefold()


def build_preference_pairs(mistakes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build rejected-vs-corrected preference pairs from mistake records.

    A record whose rejected and corrected outputs are identical
    carries no preference signal, so it contributes no pair
    instead of a pair that teaches nothing. Exact and near
    duplicates are removed first so repeated examples cannot
    inflate the training signal.
    """
    unique, _ = dedupe_mistakes(mistakes)
    return _preference_pairs_from_unique(unique)


def _preference_pairs_from_unique(
    unique: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Callers that already deduped (the summary and
    # the improve command) build pairs from that one
    # dedupe instead of deduping the same records
    # again for the same verdicts.
    return [
        {
            "prompt": mistake["prompt"],
            "rejected": mistake["rejected"],
            "corrected": mistake["corrected"],
            "route": _route_display_name(mistake),
        }
        for mistake in unique
        if _normalized_output(mistake["rejected"]) != _normalized_output(mistake["corrected"])
    ]


def _key_terms(text: str) -> list[str]:
    stopwords = {"the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "is", "to", "of", "a", "an"}
    terms: list[str] = []
    # Unicode letters and marks, not only a-z:
    # tokenizing only Latin letters drops every word
    # of a non-Latin correction, so its regression
    # case falls back to demanding the whole
    # corrected text verbatim instead of keying on
    # its terms. Combining marks belong to their
    # word, so a script written with them still
    # tokenizes into whole words.
    tokens: list[str] = []
    current: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in "LMN" or (current and char in "-_"):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    for token in tokens:
        if not unicodedata.category(token[0]).startswith("L"):
            continue
        folded = token.casefold()
        if len(folded) >= 4 and folded not in stopwords and folded not in {term.casefold() for term in terms}:
            terms.append(token)
        if len(terms) >= 5:
            break
    return terms or [text.strip()]


def mistake_regression_cases(mistakes: list[dict[str, Any]]) -> list[EvalCase]:
    """Turn fixed mistakes into regression cases keyed to corrected outputs."""
    unique, _ = dedupe_mistakes(mistakes)
    return _regression_cases_from_unique(unique)


def _regression_cases_from_unique(
    unique: list[dict[str, Any]],
) -> list[EvalCase]:
    # As with preference pairs, a caller holding the
    # one dedupe result reuses it instead of deduping
    # the same records again.
    cases: list[EvalCase] = []
    for index, mistake in enumerate(unique, start=1):
        if _normalized_output(mistake["rejected"]) == _normalized_output(mistake["corrected"]):
            continue
        cases.append(
            EvalCase(
                f"mistake-regression-{index}",
                str(mistake["prompt"]),
                _key_terms(str(mistake["corrected"])),
                # Store the folded route as the intent,
                # as the dataset loader stores folded
                # intents: "Chat" beside "chat" is one
                # intent, and keeping the display
                # spelling would split it downstream.
                _fold_route_name(mistake.get("route", "unknown")),
            )
        )
    return cases


def check_mistake_regressions(
    mistakes: list[dict[str, Any]], responder: Callable[[str], str]
) -> dict[str, Any]:
    """Verify a responder still fixes known mistakes instead of repeating them."""
    cases = mistake_regression_cases(mistakes)
    if not cases:
        raise ValueError("At least one usable mistake record is required")
    if not callable(responder):
        # A responder that is not callable is a caller
        # error, not a responder that fails every case:
        # recording it as a per-case TypeError failure
        # would report a broken argument as a model that
        # answered nothing, as the dialogue cross-check
        # rejects non-callable responders before any
        # case runs.
        raise ValueError("Responder must be a callable")
    # Compare through the same folding that decides
    # whether a record carries preference signal: a
    # rejected output repeated with different spacing
    # or case is still the rejected output, and a
    # strip-and-casefold comparison would let it pass
    # as a fix. One prompt can carry several known
    # rejected outputs (the dedupe keeps records that
    # differ in their rejected or corrected text), so
    # every rejected output for the prompt is kept: a
    # single last-seen value would let a responder
    # repeat an earlier rejected output and still pass
    # whenever it scores the key terms.
    rejected_by_prompt: dict[str, set[str]] = {}
    for mistake in mistakes:
        # A record whose rejected and corrected outputs
        # fold alike carries no preference signal and
        # builds no regression case, so its rejected text
        # is its corrected text: forbidding it would fail
        # a responder for returning the very output that
        # record states as correct.
        if _normalized_output(mistake["rejected"]) == _normalized_output(
            mistake["corrected"]
        ):
            continue
        rejected_by_prompt.setdefault(_normalized_output(mistake["prompt"]), set()).add(
            _normalized_output(mistake["rejected"])
        )
    results = []
    passed = 0
    for case in cases:
        # One responder failing on one prompt must not
        # abort the whole regression check, as in the
        # dialogue cross-check: the case fails, the
        # failure is named, and the remaining cases
        # still verify instead of losing every result
        # to one broken prompt.
        failure = None
        try:
            output = responder(case.prompt)
            scored = score_output(output, case.expected_contains)
        except Exception as exc:  # noqa: BLE001 - responder boundary
            output = ""
            scored = {
                "score": 0.0,
                "matched": [],
                "missing": list(case.expected_contains),
            }
            failure = type(exc).__name__
        # Decide on exact coverage, not the rounded
        # score: a response missing one of 20,000 key
        # phrases reports score 1.0 after rounding, but
        # it did not cover every expectation, as in
        # evaluate.
        ok = failure is None and not scored["missing"] and _normalized_output(output) not in rejected_by_prompt.get(_normalized_output(case.prompt), set())
        passed += int(ok)
        result = {"id": case.case_id, "intent": case.intent, "passed": ok, **scored, "output": output}
        if failure is not None:
            result["failure"] = failure
        results.append(result)
    return {
        "total": len(cases),
        "passed": passed,
        "accuracy": round(passed / len(cases), 4),
        "failed": [item["id"] for item in results if not item["passed"]],
        "results": results,
    }


def summarize_mistakes(mistakes: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize mistake numbers: route counts, weakest route and margins."""
    return _summarize_mistakes(mistakes)


def _summarize_mistakes(
    mistakes: list[dict[str, Any]],
    unique: list[dict[str, Any]] | None = None,
    dedup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # A caller that already deduped these records
    # (the improve command) passes that one result
    # in instead of the summary deduping them again.
    if not isinstance(mistakes, (list, tuple)):
        # A bare string or mapping is not a list of
        # records: iterating it would count its
        # characters or keys as mistakes instead of
        # naming the caller error.
        raise ValueError("mistakes must be a list of mistake records")
    if not mistakes:
        raise ValueError("At least one mistake record is required")
    for mistake in mistakes:
        if not isinstance(mistake, dict):
            raise ValueError("mistake records must be objects")
    # Routes fold the way the fingerprint and the
    # near-duplicate check fold them (case and
    # whitespace runs folded): "Chat" and " chat " are one route,
    # so counting the exact spellings would split its
    # mistakes, shrink its share and could name the
    # wrong weakest route. The first-seen spelling
    # names the route in the summary.
    route_display: dict[str, str] = {}

    def display_route(mistake: dict[str, Any]) -> str:
        raw_name = mistake.get("route", "unknown")
        name = (str(raw_name).strip() if raw_name is not None else "") or "unknown"
        return route_display.setdefault(_fold_route_name(name), name)

    by_route = Counter(display_route(mistake) for mistake in mistakes)
    # Break count ties on the folded route name, as
    # routes are grouped: the first-seen spelling is
    # display only, so breaking a tie on it would
    # name "Bravo" weakest ahead of "alpha" on letter
    # case alone, and the same folded data would name
    # a different weakest route when another spelling
    # is seen first.
    weakest_route, weakest_count = sorted(
        by_route.items(), key=lambda item: (-item[1], _fold_route_name(item[0]))
    )[0]

    def exact_score(value: Any) -> Fraction | None:
        # Scores are accuracies: only a finite number in
        # 0..1 counts. A NaN, infinite, out-of-range,
        # boolean or non-numeric score from a direct
        # caller must not poison the margin or route
        # accuracy (and every priority derived from
        # them) with an impossible accuracy. Decimal
        # and Fraction scores are stored numbers, as
        # the gates accept, and the range is judged on
        # the stored value: float() on a huge int score
        # raises OverflowError instead of filtering it.
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, Decimal) and not value.is_finite():
            return None
        if not 0 <= value <= 1:
            return None
        # Keep the exact stored value, as the gates do:
        # converting to float first can tie two routes
        # whose exact accuracies differ (a Fraction 1/3
        # and a Decimal 0.33333333333333334 share one
        # float, yet the fraction is the weaker route),
        # and the weakest-route ranking below would
        # name the wrong route on alphabetical order.
        if isinstance(value, float):
            # A float score states a decimal accuracy,
            # so its exact value is the decimal it
            # spells, as in the accuracy gates.
            return Fraction(Decimal(str(value)))
        if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
            # Fraction(Decimal) materializes
            # 10**exponent: an exponent this far out
            # names a value below float resolution, so
            # its float conversion already decides it,
            # as in the experiment gate.
            return Fraction(float(value))
        return Fraction(value)

    margins: list[Fraction] = []
    for mistake in mistakes:
        before = exact_score(mistake.get("score_before"))
        after = exact_score(mistake.get("score_after"))
        if before is not None and after is not None:
            margins.append(after - before)
    if unique is None or dedup is None:
        unique, dedup = dedupe_mistakes(mistakes)
    route_scores: dict[str, list[Fraction]] = {}
    for mistake in mistakes:
        score = exact_score(mistake.get("score_after"))
        if score is not None:
            route_scores.setdefault(display_route(mistake), []).append(score)
    raw_route_accuracy = {
        route: sum(scores, Fraction(0)) / len(scores)
        for route, scores in sorted(
            route_scores.items(), key=lambda item: _fold_route_name(item[0])
        )
    }
    route_accuracy = {
        route: round(float(accuracy), 4)
        for route, accuracy in raw_route_accuracy.items()
    }
    # Rank the weakest route on the exact raw
    # accuracy, not the rounded report value: two
    # routes can both report 0.9 while their raw
    # accuracies differ, and the weaker one must
    # still rank first, as with weakest intents in
    # accuracy_report.
    weakest_accuracy_route = (
        sorted(
            raw_route_accuracy.items(),
            key=lambda item: (item[1], _fold_route_name(item[0])),
        )[0][0]
        if raw_route_accuracy
        else None
    )
    return {
        "total": len(mistakes),
        "unique_total": dedup["kept"],
        "duplicates_removed": dedup["removed"],
        # Order routes on the folded name, as they
        # are grouped: the first-seen spelling is
        # display only, so ordering on it would let
        # letter case move a route in the summary.
        "by_route": dict(
            sorted(by_route.items(), key=lambda item: _fold_route_name(item[0]))
        ),
        "route_accuracy": route_accuracy,
        "weakest_route": weakest_route,
        "weakest_accuracy_route": weakest_accuracy_route,
        "weakest_route_share": round(weakest_count / len(mistakes), 4),
        # Decide the margin on the exact stored scores,
        # report the rounded one: float subtraction can
        # move the mean across a rounding boundary the
        # exact margins never cross, as in the gates.
        "average_margin": round(float(sum(margins, Fraction(0)) / len(margins)), 4) if margins else None,
        "preference_pair_count": len(_preference_pairs_from_unique(unique)),
    }


def propose_methods(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank improvement methods from mistake numbers.

    Scores are deterministic heuristics for ordering experiments. A method
    only ships when the experiment gate accepts measured results.
    """
    if not isinstance(summary, dict):
        raise ValueError("Summary must be a mistake summary mapping")
    total = summary.get("total", 0)
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise ValueError("Summary total must be a positive integer")
    weakest_share_value = summary.get("weakest_route_share", 0.0)
    # Decimal and Fraction summary numbers are stored
    # numbers, as the gates accept, and finiteness and
    # range are judged on the stored value: float() on
    # a huge int share raises OverflowError instead of
    # the range verdict.
    if (
        isinstance(weakest_share_value, bool)
        or not isinstance(weakest_share_value, (int, float, Decimal, Fraction))
        or (isinstance(weakest_share_value, float) and not math.isfinite(weakest_share_value))
        or (isinstance(weakest_share_value, Decimal) and not weakest_share_value.is_finite())
        or not 0 <= weakest_share_value <= 1
    ):
        raise ValueError("Summary weakest_route_share must be a number between 0 and 1")
    # Rank on the exact stored share, report rounded
    # priorities: converting to float first can move
    # two raw priorities across each other, as in the
    # gates.
    def exact(value: int | float | Decimal | Fraction) -> Fraction:
        if isinstance(value, float):
            # A float share or margin states a decimal
            # quantity (a rounded summary value), so
            # its exact value is the decimal it spells,
            # as in the accuracy gates.
            return Fraction(Decimal(str(value)))
        if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
            # Fraction(Decimal) materializes
            # 10**exponent: an exponent this far out
            # names a value below float resolution, so
            # its float conversion already decides it,
            # as in the experiment gate.
            return Fraction(float(value))
        return Fraction(value)

    share_exact = exact(weakest_share_value)
    average_margin = summary.get("average_margin")
    # A NaN or infinite margin must fail loudly instead of
    # silently reading as a strong or weak margin signal,
    # and a NaN share must not produce NaN priority scores
    # with an arbitrary ranking.
    if average_margin is not None and (
        isinstance(average_margin, bool)
        or not isinstance(average_margin, (int, float, Decimal, Fraction))
        or (isinstance(average_margin, float) and not math.isfinite(average_margin))
        or (isinstance(average_margin, Decimal) and not average_margin.is_finite())
    ):
        raise ValueError("Summary average_margin must be a finite number")
    weakest_route = summary.get("weakest_route", "unknown")
    if not isinstance(weakest_route, str) or not weakest_route.strip():
        # Every route-targeted method names this value as
        # its target: a non-string or blank route would
        # aim seed expansion and retraining at a target
        # no route answers to.
        raise ValueError("Summary weakest_route must be a non-empty string")
    # Method targets name routes the way the summary counts
    # them: folded, so a padded or capitalised spelling aims
    # seed expansion at the route itself instead of a
    # spelling no route answers to.
    weakest_route = _fold_route_name(weakest_route)
    by_route = summary.get("by_route")
    if by_route is not None:
        # The ranking reads weakest_route and its share as
        # measured facts, so when the summary carries the
        # route counts they must reconcile with them: a
        # share or weakest route the counts contradict
        # would rank seed expansion on numbers nobody
        # measured, as a stored accuracy contradicting
        # its own counts would mislead the promotion gate.
        if not isinstance(by_route, dict) or not by_route:
            raise ValueError("Summary by_route must be a non-empty route count mapping")
        folded_counts: dict[str, int] = {}
        for route_name, route_count in by_route.items():
            if not isinstance(route_name, str) or not route_name.strip():
                raise ValueError("Summary by_route route names must be non-empty strings")
            if _fold_route_name(route_name) in folded_counts:
                raise ValueError(f"Summary by_route route {route_name} is duplicated")
            if isinstance(route_count, bool) or not isinstance(route_count, int) or route_count <= 0:
                raise ValueError(f"Summary by_route count for {route_name} must be a positive integer")
            folded_counts[_fold_route_name(route_name)] = route_count
        if sum(folded_counts.values()) != total:
            raise ValueError("Summary by_route counts do not match its total")
        weakest_count = max(folded_counts.values())
        if folded_counts.get(_fold_route_name(weakest_route)) != weakest_count:
            raise ValueError("Summary weakest_route does not match its by_route counts")
        if abs(share_exact - Fraction(weakest_count, total)) > Fraction(1, 5000):
            raise ValueError("Summary weakest_route_share does not match its by_route counts")
    # Clamp on the stored margin before converting:
    # float() on a huge int margin raises
    # OverflowError, while the clamped signal for any
    # margin at or beyond the ends is already decided.
    if average_margin is None:
        margin_signal = Fraction(1, 2)
    elif average_margin >= 1:
        margin_signal = Fraction(0)
    elif average_margin <= 0:
        margin_signal = Fraction(1)
    else:
        margin_signal = Fraction(1) - exact(average_margin)

    # Rank on the raw exact priorities, report the
    # rounded scores: sorting on the rounded values
    # orders two methods whose raw priorities differ
    # by less than the rounding step alphabetically
    # instead of by priority, as with weakest intents
    # ranked on raw accuracy.
    raw_methods = [
        (
            "seed_expansion",
            weakest_route,
            Fraction(45, 100) + Fraction(55, 100) * share_exact,
            "Weakest route carries the largest share of mistakes.",
        ),
        (
            "preference_pair_training",
            "all_routes",
            Fraction(40, 100) + Fraction(40, 100) * margin_signal,
            "Rejected-vs-corrected pairs directly encode the fixes.",
        ),
        (
            "margin_retrain",
            weakest_route,
            Fraction(30, 100) + Fraction(50, 100) * margin_signal,
            "Low score margins point at weak decision boundaries.",
        ),
        (
            "route_rule_fix",
            weakest_route,
            Fraction(25, 100) + Fraction(45, 100) * share_exact,
            "Repeated mistakes on one route often need a routing fix.",
        ),
        (
            "dialogue_cross_check",
            "all_routes",
            Fraction(35, 100),
            "Cross-model disagreements expose mistakes single-model eval misses.",
        ),
        (
            "catalog_repair",
            "catalog",
            Fraction(20, 100),
            "Stale catalog entries can misroute otherwise correct models.",
        ),
    ]
    return [
        {
            "method": method,
            "target": target,
            "priority_score": round(float(priority), 4),
            "reason": reason,
        }
        for method, target, priority, reason in sorted(
            raw_methods, key=lambda item: (-item[2], item[0])
        )
    ]


def experiment_gate(
    baseline_score: float,
    candidate_score: float,
    tests_passed: bool,
    min_gain: float = 0.0,
) -> dict[str, Any]:
    """Accept a candidate only when tests pass and accuracy improves or holds."""
    for name, value in (
        ("baseline_score", baseline_score),
        ("candidate_score", candidate_score),
        ("min_gain", min_gain),
    ):
        # Scores decoded with parse_float=Decimal or
        # built as Fractions are stored numbers too, as
        # the parameter counter accepts Decimal and
        # Fraction leaves: rejecting them would fail a
        # verified gate on a number the caller holds.
        # Judge finiteness and range on the stored value
        # itself, before any float conversion: float()
        # on a huge int or Fraction raises OverflowError,
        # leaking a crash instead of the range verdict
        # below.
        if isinstance(value, bool) or not isinstance(
            value, (int, float, Decimal, Fraction)
        ):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError(f"{name} must be a finite number")
    for name, value in (
        ("baseline_score", baseline_score),
        ("candidate_score", candidate_score),
    ):
        if not 0 <= value <= 1:
            # Scores are accuracies: a value outside
            # 0..1 is not an accuracy, and accepting it
            # would claim accuracy improved on a number
            # no accuracy can take.
            raise ValueError(f"{name} must be between 0 and 1")
    if not isinstance(tests_passed, bool):
        raise ValueError("tests_passed must be a boolean")
    if min_gain > 1:
        # Accuracy gains cannot exceed 1, so a minimum
        # gain above 1 can never be met: rejecting it
        # names the caller error instead of hiding it
        # behind an ordinary accuracy rejection.
        raise ValueError("min_gain must not exceed 1")
    if min_gain < 0:
        # A negative minimum gain would accept an
        # accuracy regression while the reason text
        # claims accuracy held: the gate only accepts
        # improvements or holds.
        raise ValueError("min_gain must not be negative")
    # Decide on the exact stored delta, report the
    # rounded one: rounding first would accept a gain
    # below the minimum (0.00004 rounds to 0.0 yet is
    # under a 0.0001 minimum) or reject one above it,
    # and subtracting the float conversions would
    # reject an exact Decimal or Fraction gain at the
    # minimum (0.3 - 0.1 is 0.1999... in binary
    # floating point, under an exact 0.2 minimum).
    def exact(value: int | float | Decimal | Fraction) -> Fraction:
        if isinstance(value, float):
            # A float score states a decimal accuracy
            # (a JSON number or a rounded report value),
            # so its exact value is the decimal it
            # spells, as in the accuracy gates: the
            # binary expansion of 0.3 minus that of 0.1
            # sits under an exact 0.2 minimum gain, and
            # deciding on it would reject a float gain
            # the gate accepts from Decimal or Fraction
            # scores stating the same numbers.
            return Fraction(Decimal(str(value)))
        if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
            # Fraction(Decimal) materializes
            # 10**exponent: an exponent this far out
            # names a value below float resolution, so
            # its float conversion already decides it.
            return Fraction(float(value))
        return Fraction(value)

    raw_delta = exact(candidate_score) - exact(baseline_score)
    delta = round(float(raw_delta), 4)
    accepted = tests_passed and raw_delta >= exact(min_gain)
    if not tests_passed:
        reason = "Rejected: regression tests did not pass."
    elif accepted and raw_delta > 0:
        reason = "Accepted: tests passed and accuracy improved."
    elif accepted:
        reason = "Accepted: tests passed and accuracy held."
    else:
        reason = "Rejected: accuracy did not meet the minimum gain."
    return {
        "accepted": accepted,
        "baseline_score": round(float(baseline_score), 4),
        "candidate_score": round(float(candidate_score), 4),
        "delta": delta,
        "tests_passed": tests_passed,
        "reason": reason,
    }


def dialogue_cross_check(
    cases: list[EvalCase],
    responders: dict[str, Callable[[str], str]],
) -> dict[str, Any]:
    """Ask several responders the same prompts and flag disagreements.

    Responders are plain callables so local models, endpoint clients and
    test doubles can all take part. A case is a disagreement when the best
    and worst scores differ by at least 0.5.
    """
    if not isinstance(cases, (list, tuple)):
        raise ValueError("Cases must be a list of evaluation cases")
    if not cases:
        raise ValueError("At least one evaluation case is required")
    if not isinstance(responders, dict):
        raise ValueError("Responders must be a mapping of names to callables")
    if not responders:
        raise ValueError("At least one responder is required")
    seen_responder_names: set[str] = set()
    for responder_name, responder in responders.items():
        # The report sorts responder names and keys every
        # score by them: a non-string or blank name crashes
        # the sort or names a responder nobody can review,
        # instead of failing as the caller error it is.
        if not isinstance(responder_name, str) or not responder_name.strip():
            raise ValueError("Responder names must be non-empty strings")
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in responder_name
        ):
            # An invisible character makes one responder
            # name impersonate another in the report
            # while keying scores separately, as a case
            # id carrying one impersonates a clean id:
            # reject it instead of reporting one
            # responder as two.
            raise ValueError(
                "Responder names must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in responder_name):
            # A blank-rendering character shows as
            # nothing in the report yet keys scores
            # separately, so it reports one responder
            # as two the same way.
            raise ValueError(
                "Responder names must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(responder_name):
            # An unassigned or private-use character
            # shows as a box or blank in the report yet
            # keys scores separately, so it reports one
            # responder as two the same way, as case
            # identities already refuse it by name.
            raise ValueError(
                "Responder names must not contain unassigned or "
                "private-use characters"
            )
        if _contains_orphan_mark(responder_name):
            # An orphan combining mark renders on a
            # dotted placeholder or vanishes in the
            # report yet keys scores separately, so it
            # reports one responder as two the same
            # way. Real unicode names still report.
            raise ValueError(
                "Responder names must not contain orphan combining marks"
            )
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in responder_name):
            # A Cyrillic lookalike letter reads as the
            # Latin letter or digit it resembles in the
            # report yet keys scores separately, so it
            # reports one responder as two the same way.
            raise ValueError(
                "Responder names must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in responder_name):
            # A Greek lookalike letter reads as the
            # Latin letter it resembles in the report
            # yet keys scores separately, so it reports
            # one responder as two the same way.
            raise ValueError(
                "Responder names must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(responder_name):
            # A fullwidth letter or digit reads as the
            # ASCII letter or digit in the report yet
            # keys scores separately, so it reports
            # one responder as two the same way.
            raise ValueError(
                "Responder names must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(responder_name)
        if family is not None:
            # A compatibility-folding form reads as
            # the plain spelling in the report yet keys
            # scores separately, so it reports one
            # responder as two the same way.
            raise ValueError(
                f"Responder names must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(responder_name)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"Responder names must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(responder_name):
            # A dot-shaped character reads as the dot
            # separator in listings yet keys scores
            # separately, so it reports one responder
            # as two the same way a lookalike letter
            # does.
            raise ValueError(
                "Responder names must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(responder_name):
            # A slash-shaped character reads as the
            # slash separator in listings yet keys
            # scores separately, so it reports one
            # responder as two the same way a dot
            # impostor does.
            raise ValueError(
                "Responder names must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(responder_name):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet keys
            # scores separately, so it reports one
            # responder as two the same way a slash
            # impostor does.
            raise ValueError(
                "Responder names must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(responder_name):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "Responder names must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(responder_name):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "Responder names must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(responder_name):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "Responder names must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(responder_name):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "Responder names must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(responder_name):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "Responder names must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(responder_name):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "Responder names must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(responder_name):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "Responder names must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(responder_name):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a
            # different responder, so it reports one responder
            # as two the same way an angle impostor does.
            raise ValueError(
                "Responder names must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(responder_name):
            # A semicolon-shaped character reads as the
            # parameter separator in listings yet compares
            # as a different responder, so it reports one
            # responder as two the same way a colon
            # impostor does.
            raise ValueError(
                "Responder names must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(responder_name):
            # A comma-shaped character reads as the list
            # separator in listings yet compares as a
            # different responder, so it reports one responder
            # as two the same way a semicolon impostor does.
            raise ValueError(
                "Responder names must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(responder_name):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a comma impostor does.
            raise ValueError(
                "Responder names must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(responder_name):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                "Responder names must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(responder_name):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "Responder names must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(responder_name):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "Responder names must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(responder_name):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                "Responder names must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(responder_name):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "Responder names must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(responder_name):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "Responder names must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(responder_name):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "Responder names must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(responder_name):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                "Responder names must not contain cross impersonator characters"
            )
        if _contains_division_impostor(responder_name):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "Responder names must not contain division impersonator characters"
            )
        if _contains_grave_impostor(responder_name):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                "Responder names must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(responder_name):
            # A dollar-shaped character reads as the currency
            # marker in listings yet compares as a different
            # responder, so it reports one responder as two the
            # same way a grave impostor does.
            raise ValueError(
                "Responder names must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(responder_name):
            # A percent-shaped character reads as the format
            # marker in listings yet compares as a different
            # responder, so it reports one responder as two the
            # same way a dollar impostor does.
            raise ValueError(
                "Responder names must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(responder_name):
            # An equals-shaped character reads as the assignment
            # separator in listings yet compares as a different
            # responder, so it reports one responder as two the
            # same way a percent impostor does.
            raise ValueError(
                "Responder names must not contain equals impersonator characters"
            )
        if _contains_at_impostor(responder_name):
            # An at-shaped character reads as the mention
            # marker in listings yet compares as a different
            # responder, so it reports one responder as two the
            # same way an equals impostor does.
            raise ValueError(
                "Responder names must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(responder_name):
            # A backslash-shaped character reads as the path
            # separator in listings yet compares as a different
            # responder, so it reports one responder as two the
            # same way an at-sign impostor does.
            raise ValueError(
                "Responder names must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in responder_name):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # keys scores separately, so it reports one
            # responder as two the same way a slash
            # impostor does. Plain spaces stay valid:
            # multi-word responder names use them.
            raise ValueError(
                "Responder names must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(responder_name):
            # A decomposed spelling renders as the
            # composed spelling in listings yet keys
            # scores separately, so it reports one
            # responder as two the same way a whitespace
            # impostor does.
            raise ValueError(
                "Responder names must not contain decomposed impersonator characters"
            )
        # Names fold the way intent names fold across
        # reports: "Model-A" beside " model-a " names one
        # responder twice, and keying scores by both
        # spellings would report one responder as two
        # instead of failing as the caller error it is.
        folded_name = " ".join(
            unicodedata.normalize("NFC", responder_name).split()
        ).casefold()
        if folded_name in seen_responder_names:
            raise ValueError(
                f"Responder name {responder_name.strip()} is duplicated"
            )
        seen_responder_names.add(folded_name)
        # A responder that is not callable is a caller
        # error, not a responder that fails every case:
        # recording it as a per-case TypeError failure
        # would report a broken mapping as a model that
        # answered nothing, as evaluate rejects a client
        # without a complete method before any case runs.
        if not callable(responder):
            raise ValueError("Responders must be callables")
    seen_case_ids: set[str] = set()
    for case in cases:
        # A direct caller may hand over plain dicts
        # instead of EvalCase records: reading .case_id
        # off one leaks an AttributeError instead of the
        # caller error it is, so reject non-records
        # before any attribute access.
        if not isinstance(case, EvalCase):
            raise ValueError("Cases must be eval case records")
        # The dataset loader rejects empty and folded-
        # duplicate case ids, but a direct caller builds
        # EvalCase objects itself: a repeated id would
        # make the disagreements list name two cases
        # with one id, and an empty id or prompt cannot
        # be reviewed. Fail loudly before any responder
        # is called, as the loader does at load time.
        if (
            not isinstance(case.case_id, str)
            or not case.case_id.strip()
            or not isinstance(case.prompt, str)
            or not case.prompt.strip()
        ):
            raise ValueError("Cases must carry a non-empty id and prompt")
        folded_id = " ".join(
            unicodedata.normalize("NFC", case.case_id).split()
        ).casefold()
        if folded_id in seen_case_ids:
            raise ValueError(f"Duplicate case id {case.case_id!r}")
        seen_case_ids.add(folded_id)
        # A case with no usable expected phrases is
        # malformed input, not a responder failure:
        # scoring it raises inside the responder loop,
        # where every responder would be named as
        # failed and its real output discarded behind a
        # zero consensus. Fail loudly before any
        # responder is called, as the dataset loader
        # rejects such a case at load time.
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
    if len(responders) < 2:
        # A cross-check compares responders against each
        # other: with one responder the best and worst
        # scores are the same number, so no case can ever
        # disagree and a clean report would claim an
        # agreement nobody measured.
        raise ValueError("At least two responders are required")
    # Exact and near-duplicate cases measure one prompt
    # twice: counting both would weight its consensus
    # twice and could list one disagreement under two
    # ids, as duplicate cases would distort accuracy in
    # evaluate. The duplicate-id rejection above still
    # applies first, so one id never names two cases.
    unique_cases, dedup = dedupe_cases(cases)

    # Order responders and every per-case map on the
    # folded responder name, as duplicate names are
    # rejected on it: the caller spelling is display
    # only, so ordering on it would list "Bravo"
    # before "alpha" on letter case alone. Fold and
    # sort once here instead of refolding every name
    # for every case, which grew the fold count with
    # the case count for the same order.
    folded_order = sorted(
        responders,
        key=lambda name: " ".join(
            unicodedata.normalize("NFC", name).split()
        ).casefold(),
    )

    results = []
    disagreements = []
    consensus_total = Fraction(0)
    first_failure: BaseException | None = None
    failed_attempts = 0
    for case in unique_cases:
        scores: dict[str, float] = {}
        raw_scores: dict[str, Fraction] = {}
        outputs: dict[str, str] = {}
        failures: dict[str, str] = {}
        for name, responder in responders.items():
            # One responder failing on one prompt must not
            # abort the whole cross-check: it scores zero
            # for that case and the failure is named, so
            # the remaining responders still compare.
            try:
                output = responder(case.prompt)
                scored = score_output(output, case.expected_contains)
                scores[name] = float(scored["score"])
                # Decide spread and consensus on exact
                # coverage, not the rounded score: the
                # reported score rounds to four places,
                # so 19,999 of 20,000 phrases reports
                # 1.0 while its raw coverage is 0.99995,
                # and float subtraction puts an exact
                # 0.5 spread (0.7 - 0.2) just under the
                # disagreement threshold.
                raw_scores[name] = Fraction(
                    len(scored["matched"]),
                    len(scored["matched"]) + len(scored["missing"]),
                )
                outputs[name] = output
            except Exception as exc:  # noqa: BLE001 - responder boundary
                scores[name] = 0.0
                raw_scores[name] = Fraction(0)
                outputs[name] = ""
                failures[name] = type(exc).__name__
                failed_attempts += 1
                if first_failure is None:
                    first_failure = exc
        best = max(raw_scores.values())
        worst = min(raw_scores.values())
        raw_consensus = sum(raw_scores.values()) / len(raw_scores)
        consensus = round(float(raw_consensus), 4)
        consensus_total += raw_consensus
        # Decide on the exact spread, report the
        # rounded one: a raw spread of 0.49996 rounds
        # to 0.5 yet is under the 0.5 disagreement
        # threshold.
        disagreement = (best - worst) >= Fraction(1, 2)
        entry = {
            "id": case.case_id,
            "scores": {name: scores[name] for name in folded_order},
            "consensus_score": consensus,
            "spread": round(float(best - worst), 4),
            "disagreement": disagreement,
            "outputs": {name: outputs[name] for name in folded_order},
        }
        if failures:
            entry["failures"] = {
                name: failures[name] for name in folded_order if name in failures
            }
        results.append(entry)
        if disagreement:
            disagreements.append(case.case_id)

    if (
        first_failure is not None
        and failed_attempts == len(unique_cases) * len(responders)
    ):
        # Every responder failed every case, so no
        # endpoint produced anything to measure: a
        # report of all-zero consensus would present
        # a broken endpoint as a comparison that
        # measured nothing, so the run fails with the
        # first responder error instead, as evaluate
        # does when every case fails at the client.
        raise first_failure

    return {
        "case_count": len(unique_cases),
        "responders": folded_order,
        "average_consensus_score": round(float(consensus_total / len(unique_cases)), 4),
        "dedup": dedup,
        "disagreements": disagreements,
        "results": results,
        "notice": "Disagreements are review candidates, not proof of which responder is right.",
    }


def select_checkpoint(
    history: list[dict[str, Any]],
    current: str | None = None,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Decide promote, keep or roll back from checkpoint history.

    ``experiment_gate`` judges one candidate against one baseline;
    a training run produces a history, and the deployed checkpoint
    can end up worse than an earlier one. Each history record names
    a checkpoint, its fixed-holdout score and whether its
    regression tests passed. Only test-passing checkpoints are
    eligible, the best eligible score wins (earliest on a tie, so
    an equal later checkpoint never churns the deployment), and:

    - no current checkpoint: ``promote`` the best eligible one;
    - current is the best, or within ``tolerance`` of it: ``keep``;
    - a better eligible checkpoint came after current: ``promote``;
    - current regressed past ``tolerance`` (or its tests failed)
      against an earlier best: ``rollback`` to that best;
    - nothing eligible: ``rollback`` with no selection when a
      current checkpoint is deployed, else ``none`` — a broken
      deployment is named, never silently kept.
    """

    def exact(value: Any, name: str) -> Fraction:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, Decimal, Fraction)
        ):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError(f"{name} must be a finite number")
        # Judge the range on the stored value before
        # any exact conversion, as the holdout split
        # does: Fraction(Decimal("1E+10000000"))
        # materializes a ten-million-digit integer for
        # a tolerance or score plainly outside 0..1,
        # so a tiny stated value could hang the
        # checkpoint decision instead of taking the
        # range verdict both callers already give.
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        if isinstance(value, float):
            return Fraction(Decimal(str(value)))
        if isinstance(value, Decimal):
            if value.as_tuple().exponent < -10_000:
                return Fraction(float(value))
        return Fraction(value)

    exact_tolerance = exact(tolerance, "tolerance")
    if not 0 <= exact_tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    if not isinstance(history, (list, tuple)) or not history:
        raise ValueError("history must be a non-empty list of checkpoints")
    if current is not None and (
        not isinstance(current, str) or not current.strip()
    ):
        raise ValueError("current must be a non-empty checkpoint name")
    if current is not None and any(
        unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        for char in current
    ):
        # A checkpoint name is an identity a report
        # writes back, as a holdout case id is: an
        # invisible character (a lone surrogate
        # included) names a checkpoint no report can
        # show or encode, so it takes its own verdict
        # here instead of a misleading not-in-history
        # error or an unencodable selection.
        raise ValueError(
            "current must not contain invisible characters"
        )
    if current is not None and any(
        _is_blank_rendering(char) for char in current
    ):
        # A blank-rendering character shows as nothing
        # in the decision yet keys a different checkpoint
        # identity, as an invisible character does above
        # and as responder names already refuse: a
        # blank-only current otherwise took the
        # misleading not-in-history verdict.
        raise ValueError(
            "current must not contain blank-rendering characters"
        )
    if current is not None and _contains_unassigned_or_private_use(current):
        # An unassigned or private-use character
        # shows as a box or blank in the decision yet
        # keys a different checkpoint identity, as an
        # invisible character does above and as case
        # identities already refuse: it otherwise took
        # the misleading not-in-history verdict, or
        # matched an equally unreadable history name
        # and was kept as a selection nobody can read.
        raise ValueError(
            "current must not contain unassigned or private-use characters"
        )
    if current is not None and _contains_orphan_mark(current):
        # An orphan combining mark renders on a
        # dotted placeholder or vanishes in the
        # decision yet keys a different checkpoint
        # identity the same way. A mark riding on a
        # letter stays valid.
        raise ValueError(
            "current must not contain orphan combining marks"
        )

    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, record in enumerate(history):
        if not isinstance(record, dict):
            raise ValueError(f"checkpoint {index} must be an object")
        name = record.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"checkpoint {index} name must be a non-empty string")
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for char in name
        ):
            # As with the current name above: an
            # invisible-only name passed the strip
            # check and was promoted as a blank
            # selection, and a lone-surrogate name
            # returned a decision no report write can
            # encode.
            raise ValueError(
                f"checkpoint {index} name must not contain "
                "invisible characters"
            )
        if any(_is_blank_rendering(char) for char in name):
            # As with the current name above: a
            # blank-rendering-only name passed the strip
            # check and was promoted as a blank
            # selection, and one beside visible text
            # impersonates the clean spelling while
            # keying a separate checkpoint.
            raise ValueError(
                f"checkpoint {index} name must not contain "
                "blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(name):
            # As with the current name above: an
            # unassigned or private-use character
            # passed the strip check and was promoted
            # as a selection that shows as a box or
            # blank in the decision while keying a
            # checkpoint nobody can tell from another.
            raise ValueError(
                f"checkpoint {index} name must not contain "
                "unassigned or private-use characters"
            )
        if _contains_orphan_mark(name):
            # As with the current name above: an
            # orphan combining mark was promoted as a
            # selection rendering on a placeholder,
            # while a mark riding on a letter stays
            # valid.
            raise ValueError(
                f"checkpoint {index} name must not contain "
                "orphan combining marks"
            )
        if name in seen_names:
            raise ValueError(f"duplicate checkpoint name: {name}")
        seen_names.add(name)
        if "holdout_score" not in record:
            raise ValueError(f"checkpoint {name} is missing holdout_score")
        score = exact(record["holdout_score"], f"checkpoint {name} holdout_score")
        if not 0 <= score <= 1:
            raise ValueError(
                f"checkpoint {name} holdout_score must be between 0 and 1"
            )
        if not isinstance(record.get("tests_passed"), bool):
            raise ValueError(f"checkpoint {name} tests_passed must be a boolean")
        records.append(
            {
                "name": name,
                "score": score,
                "tests_passed": record["tests_passed"],
                "index": index,
            }
        )

    current_record = None
    if current is not None:
        for record in records:
            if record["name"] == current:
                current_record = record
                break
        if current_record is None:
            raise ValueError(f"current checkpoint not in history: {current}")

    eligible = [record for record in records if record["tests_passed"]]
    best = None
    for record in eligible:
        if best is None or record["score"] > best["score"]:
            best = record

    def verdict(decision: str, selected: Any, reason: str) -> dict[str, Any]:
        return {
            "decision": decision,
            "selected": selected["name"] if selected else None,
            "current": current,
            "best_score": round(float(best["score"]), 4) if best else None,
            "current_score": (
                round(float(current_record["score"]), 4)
                if current_record
                else None
            ),
            "delta": (
                round(float(best["score"] - current_record["score"]), 4)
                if best and current_record
                else None
            ),
            "eligible_count": len(eligible),
            "history_count": len(records),
            "reason": reason,
        }

    if best is None:
        if current_record is not None:
            return verdict(
                "rollback",
                None,
                "No checkpoint passed its regression tests; the "
                "deployed checkpoint must be rolled back and no "
                "eligible replacement exists.",
            )
        return verdict(
            "none",
            None,
            "No checkpoint passed its regression tests; nothing "
            "is eligible to promote.",
        )
    if current_record is None:
        return verdict(
            "promote",
            best,
            "Best test-passing checkpoint on the fixed holdout.",
        )
    if best["name"] == current_record["name"]:
        return verdict(
            "keep",
            best,
            "Current checkpoint is the best test-passing checkpoint.",
        )
    if (
        current_record["tests_passed"]
        and best["score"] - current_record["score"] <= exact_tolerance
    ):
        return verdict(
            "keep",
            current_record,
            "Current checkpoint is within tolerance of the best "
            "test-passing checkpoint; avoiding deployment churn.",
        )
    if best["index"] > current_record["index"]:
        return verdict(
            "promote",
            best,
            "A later test-passing checkpoint beats the current "
            "checkpoint on the fixed holdout beyond tolerance.",
        )
    return verdict(
        "rollback",
        best,
        "Current checkpoint regressed beyond tolerance against "
        "an earlier test-passing checkpoint; roll back to it.",
    )
