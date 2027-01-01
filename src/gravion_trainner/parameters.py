from __future__ import annotations

import ast
import json
import math
import os
import stat
import struct
import unicodedata
import zipfile
import zlib
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

DEFAULT_TARGET_PARAMETERS = 30_000_000_000
MAX_NPY_HEADER_BYTES = 1024 * 1024
_MILESTONES = (100_000_000, 1_000_000_000, 7_000_000_000, 30_000_000_000)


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


# Cyrillic letters that read as the Latin
# letter or digit they resemble in listings
# yet compare as a different identity, so a
# catalog id or archive entry name carrying
# one impersonates the clean spelling instead
# of naming one model. Only the letters that
# look like Latin letters or digits are
# listed; other Cyrillic letters stay valid.
_CYRILLIC_LOOKALIKE_LETTERS = (
    "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
    "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
    "\u0455\u0456\u0458\u04bb\u0501"
)

# Greek letters that read as the Latin
# letter they resemble in listings yet
# compare as a different identity, so a
# catalog id or archive entry name carrying
# one impersonates the clean spelling
# instead of naming one model. Only the
# letters that look like Latin letters are
# listed; other Greek letters stay valid.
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
    # yet compares as a different identity, so it
    # impersonates the dotted spelling the same
    # way a fullwidth letter does.
    return any(char in "\u2024\u3002\ufe52\uff0e\uff61" for char in value)


def _contains_slash_impostor(value: str) -> bool:
    # A fullwidth solidus, fraction or division
    # slash, box-drawing diagonal or slash operator
    # reads as the slash separator in listings yet
    # compares as a different identity, so it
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
    # identity, so it impersonates the hyphenated
    # spelling the same way a slash impostor does:
    # hyphen, non-breaking hyphen, figure dash,
    # en dash, em dash, horizontal bar, two-em and
    # three-em dashes, small em dash, small hyphen
    # and fullwidth hyphen-minus are all dash
    # punctuation. The minus sign is a math symbol,
    # not dash punctuation, and the hyphen bullet
    # is other punctuation, so both are named
    # explicitly. The small em dash and small
    # hyphen are small-form variants too and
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
    # identity, so it impersonates the colon spelling
    # the same way an angle impostor does. Only the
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
    # different identity, so it impersonates the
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
    # identity, so it impersonates the comma spelling
    # the same way a semicolon impostor does. Only the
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
    # impersonates the piped spelling the same way a semicolon impostor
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


def count_numeric_leaves(value: Any) -> int:
    """Count numeric leaves in decoded JSON data, excluding booleans.

    Non-finite floats (NaN, Infinity) are not stored parameters:
    they fail loudly instead of inflating a verified count.
    """
    # Iterative walk: deeply nested weights must not hit the
    # recursion limit and fail a verified count.
    total = 0
    # A self-referential container from a direct caller
    # would loop the walk forever; decoded JSON cannot
    # carry one. Track ancestor identities per branch so
    # a cycle fails loudly instead of hanging a count,
    # while a shared (non-cyclic) sub-container still
    # counts at each position it occupies.
    stack: list[tuple[Any, frozenset[int]]] = [(value, frozenset())]
    while stack:
        item, ancestors = stack.pop()
        if isinstance(item, (list, tuple, set, frozenset, dict)):
            identity = id(item)
            if identity in ancestors:
                raise ValueError("Weights data contains a cyclic container")
            ancestors = ancestors | {identity}
        if isinstance(item, bool):
            continue
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Weights data contains a non-finite numeric value")
        if isinstance(item, complex):
            # A complex leaf stores two real parameters, as
            # in the .npz counter; skipping it would
            # undercount silently, and a non-finite part is
            # not a stored parameter.
            if not (math.isfinite(item.real) and math.isfinite(item.imag)):
                raise ValueError("Weights data contains a non-finite numeric value")
            total += 2
        elif isinstance(item, Decimal):
            # Decoded JSON never carries Decimal leaves, but
            # a direct caller may: a Decimal is a stored
            # numeric value, and skipping it would
            # undercount silently. A NaN or Infinity
            # Decimal is not a stored parameter.
            if not item.is_finite():
                raise ValueError("Weights data contains a non-finite numeric value")
            total += 1
        elif isinstance(item, (int, float, Fraction)):
            total += 1
        elif isinstance(item, (list, tuple, set, frozenset)):
            # Decoded JSON never carries tuples or sets,
            # but a direct caller may: tuple and set leaves
            # are stored values too, and skipping them
            # would undercount silently.
            stack.extend((child, ancestors) for child in item)
        elif isinstance(item, dict):
            stack.extend((child, ancestors) for child in item.values())
    return total


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A JSON object carrying the same key twice keeps only
    # the last value under a plain decode, so the earlier
    # leaves would vanish from the count silently: fail
    # loudly instead of reporting a plausible-looking
    # undercount.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"JSON object repeats key: {key}")
        decoded[key] = value
    return decoded


def _reject_unencodable_path(path_text: str, label: str) -> None:
    # A path carrying a null byte or a lone surrogate
    # outside the surrogateescape range names no file
    # any filesystem can hold: left to the open below
    # it leaked a raw embedded-null or codec error, or
    # a verdict quoting the path that no report write
    # could encode. Surrogateescape spellings of real
    # non-UTF-8 file names (U+DC80..U+DCFF) stay valid.
    if "\x00" in path_text or any(
        0xD800 <= ord(char) <= 0xDFFF
        and not 0xDC80 <= ord(char) <= 0xDCFF
        for char in path_text
    ):
        raise ValueError(
            f"{label} must not contain lone surrogates or null bytes"
        )


def count_parameters_in_json_file(path: str | Path) -> int:
    """Count parameters stored as numeric leaves in one JSON weights file."""
    if not isinstance(path, (str, os.PathLike)) or not isinstance(
        os.fspath(path), str
    ):
        # A non-path argument is a caller error: name it
        # with the weights verdict instead of leaking a
        # raw TypeError from Path(), as the weights-path
        # counter names its non-path items.
        raise ValueError("Weights path must be a string or path")
    _reject_unencodable_path(os.fspath(path), "Weights path")
    weights_path = Path(path)
    try:
        decoded = json.loads(
            weights_path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except OSError as exc:
        raise ValueError(f"Cannot read weights file: {exc}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Weights file must contain valid JSON: {weights_path}") from exc
    except RecursionError as exc:
        # The leaf walk below is iterative, but the JSON
        # decode itself recurses: a file nested past the
        # decoder limit must fail with the weights
        # verdict, not leak a RecursionError crash past
        # every ValueError handler.
        raise ValueError(f"Weights file must contain valid JSON: {weights_path}") from exc
    except ValueError as exc:
        # An integer past the int-from-string digit
        # limit fails the decode with that raw limit
        # error, naming no file: it is not valid stored
        # JSON for this counter, as the dataset loader
        # already wraps it with its line verdict. A
        # repeated key keeps its own verdict above.
        if str(exc).startswith("JSON object repeats key"):
            raise
        raise ValueError(
            f"Weights file must contain valid JSON: {weights_path}"
        ) from exc
    total = count_numeric_leaves(decoded)
    if total == 0:
        # A JSON weights file with no numeric leaves
        # stores no weights: reporting zero would hide
        # a broken or empty file behind a
        # plausible-looking count, as with an empty
        # .npz archive.
        raise ValueError(f"Weights file contains no numeric parameters: {weights_path}")
    return total


_NUMERIC_NPY_KINDS = frozenset("fiuc")
_NON_NUMERIC_NPY_KINDS = frozenset("bmMOSUV")
_NUMERIC_NPY_SIZES = {
    "f": frozenset({2, 4, 8, 16}),
    "i": frozenset({1, 2, 4, 8}),
    "u": frozenset({1, 2, 4, 8}),
    "c": frozenset({8, 16, 32}),
}
# The units a stored datetime or timedelta array can
# carry: any other bracketed text names no stored
# array, as an unknown descr kind would.
_DATETIME_NPY_UNITS = frozenset(
    {"Y", "M", "W", "D", "h", "m", "s", "ms", "us", "μs", "ns", "ps", "fs", "as"}
)


def _parse_npy_descr(descr: str, name: str) -> tuple[str, int | None, int]:
    """Parse one plain .npy descr into kind, item size and subarray size."""
    body = descr[1:] if descr[:1] in ("<", ">", "|", "=") else descr
    # A subarray dtype ("(3,)<f4") stores several numeric
    # elements per array element: the subarray size
    # multiplies the stored count instead of reading as
    # a non-numeric kind.
    subarray = 1
    if body.startswith("("):
        close = body.find(")")
        if close < 0:
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
        raw_dims = body[1:close].split(",")
        if raw_dims and not raw_dims[-1].strip():
            # The canonical one-element shape "(3,)"
            # carries a trailing comma: only that final
            # empty part is punctuation, while an empty
            # part anywhere else ("(3,,4)", "(,3)") names
            # no stored subarray shape.
            raw_dims.pop()
        dims = [part.strip() for part in raw_dims]
        # Only ASCII digits form a descr size: other
        # digit characters are not a stored array's
        # descr, so they must not read as one, as with
        # a header lifetime's digits.
        if not dims or any(
            not dim or not (dim.isascii() and dim.isdigit()) or int(dim) <= 0
            for dim in dims
        ):
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
        for dim in dims:
            subarray *= int(dim)
        body = body[close + 1 :]
        body = body[1:] if body[:1] in ("<", ">", "|", "=") else body
    kind = body[:1]
    if kind not in _NUMERIC_NPY_KINDS and kind not in _NON_NUMERIC_NPY_KINDS:
        # A kind letter outside the stored array kinds
        # names no stored array, as an invalid element
        # size does: counting it as zero would silently
        # drop its claimed elements from a verified
        # total instead of failing the corrupt header.
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    size_text = body[1:]
    if kind in _NUMERIC_NPY_KINDS:
        if not (size_text.isascii() and size_text.isdigit()) or int(size_text) <= 0:
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
        itemsize = int(size_text)
        # Each numeric kind stores only its real element
        # sizes: a descr such as "<f3" or "<c4" names no
        # stored array, so counting its shape at the stated
        # size would report parameters no file holds.
        if itemsize not in _NUMERIC_NPY_SIZES[kind]:
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
        return kind, itemsize, subarray
    # Non-numeric kinds contribute no parameters, but
    # their sizes still name the stored array: a descr
    # such as "<Uabc" or "|b7" is a corrupt header, not
    # a text or boolean array to wave through as zero.
    if kind == "O":
        if size_text:
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    elif kind in ("M", "m"):
        size_digits, bracket, unit = size_text.partition("[")
        if (
            not (size_digits.isascii() and size_digits.isdigit())
            or int(size_digits) != 8
            or (
                bracket
                and (
                    not unit.endswith("]")
                    or unit[:-1] not in _DATETIME_NPY_UNITS
                )
            )
        ):
            raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    elif not (size_text.isascii() and size_text.isdigit()) or (
        kind == "b" and int(size_text) != 1
    ) or (kind in ("S", "U", "V") and int(size_text) == 0):
        # A zero-size text or void descr names no
        # stored array either: its elements would
        # store no bytes, so counting its shape as
        # zero would wave a corrupt header through,
        # as a boolean descr of any size but one does.
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    # A plain non-numeric kind still stores a fixed
    # number of bytes per element (one for a boolean,
    # four per text character, eight for a datetime),
    # so its payload length is verifiable like a
    # numeric entry's. An object array stores a
    # pickled stream whose length its shape cannot
    # state, so only it reports no item size.
    if kind == "O":
        return kind, None, subarray
    if kind in ("M", "m"):
        return kind, 8, subarray
    if kind == "b":
        return kind, 1, subarray
    if kind == "U":
        return kind, 4 * int(size_text), subarray
    return kind, int(size_text), subarray


def _reject_structured_field_name_impostors(field_value: str, name: str) -> None:
    # A structured descr field name — stated name or
    # title — carries the same impostor checks the
    # archive entry names already use, in the same
    # order: an invisible character, a
    # blank-rendering character, a Cyrillic or Greek
    # lookalike letter, a fullwidth letter or digit,
    # a compatibility-folding form, a lookalike
    # letter, a dot-, slash-, dash-,
    # underscore-, quote-, asterisk-, parenthesis-,
    # bracket-, brace-, angle-, colon-, semicolon-,
    # comma-, pipe-, tilde-,
    # caret-, hash-, ampersand-, question-,
    # exclamation-, plus-, cross-, division-, grave-,
    # dollar-, percent-, equals-, at-sign- or
    # backslash-shaped character, or a non-plain-space
    # whitespace character in a field name reads
    # as nothing, as the plain letter, or as the
    # ASCII separator or marker in listings yet
    # names a different field, so it impersonates
    # the clean field name the same way one does
    # in an entry name. The decomposed check runs
    # last, after the whitespace check: a combining
    # tilde on a composable letter is a tilde
    # impostor, while a genuine decomposed spelling
    # such as e with U+0301 is named as decomposed,
    # the way the endpoint validators already order
    # the two.
    if any(
        unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        for char in field_value
    ):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"invisible characters: {name}"
        )
    if any(_is_blank_rendering(char) for char in field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"blank-rendering characters: {name}"
        )
    if _contains_unassigned_or_private_use(field_value):
        # An unassigned or private-use character
        # shows as a box or blank in listings yet
        # compares as a different field, as a
        # blank-rendering character does above.
        raise ValueError("Weights archive entry field name must not contain "
            f"unassigned or private-use characters: {name}")
    if _contains_orphan_mark(field_value):
        # An orphan combining mark renders on a
        # placeholder or vanishes in listings yet
        # compares as a different field the
        # same way.
        raise ValueError("Weights archive entry field name must not contain "
            f"orphan combining marks: {name}")
    if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"Cyrillic lookalike impersonator characters: {name}"
        )
    if any(char in _GREEK_LOOKALIKE_LETTERS for char in field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"Greek lookalike impersonator characters: {name}"
        )
    if _contains_fullwidth(field_value):
        # A fullwidth letter or digit reads as the
        # ASCII letter or digit in listings yet
        # compares as a different field, so it
        # impersonates the clean field name the
        # same way a Greek lookalike does.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"fullwidth impersonator characters: {name}"
        )
    family = _compatibility_impostor_family(field_value)
    if family is not None:
        # A compatibility-folding form reads as the
        # plain spelling in listings yet compares as
        # a different field, so it impersonates the
        # clean field name the same way a fullwidth
        # letter does.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"{family} impersonator characters: {name}"
        )
    family = _lookalike_letter_family(field_value)
    if family is not None:
        # A lookalike letter reads as the plain Latin
        # letter it resembles in listings yet compares
        # as a different field, so it impersonates the
        # clean field name the same way a
        # compatibility-folding form does.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"{family} impersonator characters: {name}"
        )
    if _contains_dot_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"dot impersonator characters: {name}"
        )
    if _contains_slash_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"slash impersonator characters: {name}"
        )
    if _contains_dash_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"dash impersonator characters: {name}"
        )
    if _contains_underscore_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"underscore impersonator characters: {name}"
        )
    if _contains_quote_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"quote impersonator characters: {name}"
        )
    if _contains_asterisk_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"asterisk impersonator characters: {name}"
        )
    if _contains_parenthesis_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"parenthesis impersonator characters: {name}"
        )
    if _contains_bracket_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"bracket impersonator characters: {name}"
        )
    if _contains_brace_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"brace impersonator characters: {name}"
        )
    if _contains_angle_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"angle impersonator characters: {name}"
        )
    if _contains_colon_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"colon impersonator characters: {name}"
        )
    if _contains_semicolon_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"semicolon impersonator characters: {name}"
        )
    if _contains_comma_impostor(field_value):
        # A comma-shaped character reads as the list
        # separator in listings yet compares as a
        # different field, so it impersonates the clean
        # field name the same way a semicolon impostor
        # does. The plain comma stays valid: only its
        # lookalike forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"comma impersonator characters: {name}"
        )
    if _contains_pipe_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"pipe impersonator characters: {name}"
        )
    if _contains_tilde_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"tilde impersonator characters: {name}"
        )
    if _contains_caret_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"caret impersonator characters: {name}"
        )
    if _contains_hash_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"hash impersonator characters: {name}"
        )
    if _contains_ampersand_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"ampersand impersonator characters: {name}"
        )
    if _contains_question_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"question impersonator characters: {name}"
        )
    if _contains_exclamation_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"exclamation impersonator characters: {name}"
        )
    if _contains_plus_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"plus impersonator characters: {name}"
        )
    if _contains_cross_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"cross impersonator characters: {name}"
        )
    if _contains_division_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"division impersonator characters: {name}"
        )
    if _contains_grave_impostor(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"grave impersonator characters: {name}"
        )
    if _contains_dollar_impostor(field_value):
        # A dollar-shaped character reads as the currency
        # marker in listings yet compares as a different
        # field, so it impersonates the clean field name
        # the same way a grave impostor does. The plain
        # dollar sign stays valid: only its lookalike
        # forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"dollar impersonator characters: {name}"
        )
    if _contains_percent_impostor(field_value):
        # A percent-shaped character reads as the format
        # marker in listings yet compares as a different
        # field, so it impersonates the clean field name
        # the same way a dollar impostor does. The plain
        # percent sign stays valid: only its lookalike
        # forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"percent impersonator characters: {name}"
        )
    if _contains_equals_impostor(field_value):
        # An equals-shaped character reads as the
        # assignment separator in listings yet compares
        # as a different field, so it impersonates the
        # clean field name the same way a percent impostor
        # does. The plain equals sign stays valid: only
        # its lookalike forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"equals impersonator characters: {name}"
        )
    if _contains_at_impostor(field_value):
        # An at-shaped character reads as the mention
        # marker in listings yet compares as a different
        # field, so it impersonates the clean field name
        # the same way an equals impostor does. The plain
        # commercial at stays valid: only its lookalike
        # forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"at-sign impersonator characters: {name}"
        )
    if _contains_backslash_impostor(field_value):
        # A backslash-shaped character reads as the path
        # separator in listings yet compares as a
        # different field, so it impersonates the clean
        # field name the same way an at-sign impostor
        # does. The plain backslash stays valid: only its
        # lookalike forms are rejected.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"backslash impersonator characters: {name}"
        )
    if any(char.isspace() and char != " " for char in field_value):
        # A non-plain-space whitespace character
        # renders as a plain space in listings yet
        # compares as a different field, so it
        # impersonates the clean field name the
        # same way a grave impostor does. Plain
        # spaces stay valid: field names may
        # carry them.
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"whitespace impersonator characters: {name}"
        )
    if _contains_decomposed(field_value):
        raise ValueError(
            "Weights archive entry field name must not contain "
            f"decomposed impersonator characters: {name}"
        )


def _validate_structured_npy_descr(descr: list[Any], name: str) -> int | None:
    """Validate a structured .npy descr list and return its packed item size.

    The packed size sums every field's stored bytes, so a
    structured payload shorter than the packed size times
    its element count is truncated. Alignment padding only
    grows a stored record past its packed size, so the
    packed size is a safe minimum. An object field stores
    a pickled stream whose length its descr cannot state,
    so a record carrying one reports no packed size.
    """
    # A structured entry contributes zero parameters,
    # but its descr still names the stored array: a
    # malformed field list is a corrupt header, not a
    # record array to wave through as zero, as with a
    # non-numeric entry's invalid shape. Fields are
    # (name, format) or (name, format, shape); a titled
    # field carries its name as a (title, name) pair,
    # and a nested structured format is itself a list.
    pending = [(descr, 1)]
    packed_itemsize: int | None = 0
    while pending:
        fields, multiplier = pending.pop()
        # Field names name one field each within their
        # own record level: a repeated name states a
        # record no stored array carries, while a
        # nested record reusing an outer name names its
        # own field. An empty name is left unnamed by
        # the writer and names no field twice.
        seen_names: set[str] = set()
        for field in fields:
            if not isinstance(field, (list, tuple)) or len(field) not in (2, 3):
                raise ValueError(
                    f"Weights archive entry has an invalid .npy header: {name}"
                )
            field_name, field_format = field[0], field[1]
            field_title = ""
            if isinstance(field_name, (list, tuple)):
                if len(field_name) != 2 or any(
                    not isinstance(part, str) for part in field_name
                ):
                    raise ValueError(
                        f"Weights archive entry has an invalid .npy header: {name}"
                    )
                field_title = field_name[0]
                stated_name = field_name[1]
            elif not isinstance(field_name, str):
                raise ValueError(
                    f"Weights archive entry has an invalid .npy header: {name}"
                )
            else:
                stated_name = field_name
            if field_title:
                # A titled field carries its title beside
                # its stated name: the title names the
                # field in listings too, so a title
                # carrying an impostor or a decomposed
                # spelling impersonates the clean title
                # the same way the stated name does.
                _reject_structured_field_name_impostors(field_title, name)
            if stated_name:
                if stated_name in seen_names:
                    raise ValueError(
                        f"Weights archive entry has an invalid .npy header: {name}"
                    )
                seen_names.add(stated_name)
                _reject_structured_field_name_impostors(stated_name, name)
            shape_multiplier = 1
            if len(field) == 3:
                field_shape = field[2]
                if isinstance(field_shape, (list, tuple)):
                    invalid_shape = any(
                        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
                        for dim in field_shape
                    )
                    if not invalid_shape:
                        for dim in field_shape:
                            shape_multiplier *= dim
                else:
                    invalid_shape = (
                        isinstance(field_shape, bool)
                        or not isinstance(field_shape, int)
                        or field_shape < 0
                    )
                    if not invalid_shape:
                        shape_multiplier = field_shape
                if invalid_shape:
                    raise ValueError(
                        f"Weights archive entry has an invalid .npy header: {name}"
                    )
            if isinstance(field_format, list):
                pending.append((field_format, multiplier * shape_multiplier))
            elif isinstance(field_format, str):
                _, field_itemsize, field_subarray = _parse_npy_descr(
                    field_format, name
                )
                if field_itemsize is None:
                    packed_itemsize = None
                elif packed_itemsize is not None:
                    packed_itemsize += (
                        multiplier * shape_multiplier * field_subarray * field_itemsize
                    )
            else:
                raise ValueError(
                    f"Weights archive entry has an invalid .npy header: {name}"
                )
    return packed_itemsize


def _read_up_to(stream: Any, count: int) -> bytes:
    # Read in bounded chunks: a weights payload can be
    # far larger than memory, so only the bytes a
    # verdict needs are ever held at once.
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(min(remaining, 65536))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _count_npy_stream(stream: Any, name: str) -> int:
    """Count elements in one .npy stream using only its header.

    Only the header bytes are held in memory: the payload
    is drained in bounded chunks to measure its stored
    length (and to let an archive stream verify its
    checksum), so counting a large weights file never
    loads the whole array.
    """
    prefix = _read_up_to(stream, 12)
    if len(prefix) < 10 or prefix[:6] != b"\x93NUMPY":
        raise ValueError(f"Weights archive entry is not a .npy array: {name}")
    # The header layouts this counter reads are
    # versions 1.0, 2.0 and 3.0: any other pair (such
    # as 1.7) states a layout the counter cannot
    # verify, so counting its shape would report
    # parameters from a header nobody checked, as an
    # unknown descr kind would.
    major, minor = prefix[6], prefix[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack_from("<H", prefix, 8)[0]
        header_start = 10
    elif (major, minor) in ((2, 0), (3, 0)):
        if len(prefix) < 12:
            raise ValueError(f"Weights archive entry has a truncated header: {name}")
        header_len = struct.unpack_from("<I", prefix, 8)[0]
        header_start = 12
    else:
        raise ValueError(f"Weights archive entry has an unsupported .npy version: {name}")
    if header_len > MAX_NPY_HEADER_BYTES:
        # The header bytes are held in memory and
        # parsed before any payload verdict: a stated
        # length past the limit names no stored array
        # (a real header states one descr, order and
        # shape), so counting from it would load and
        # parse an unbounded header a corrupt entry
        # claims instead of failing the header.
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    header_end = header_start + header_len
    header_bytes = prefix + _read_up_to(stream, header_end - len(prefix))
    if len(header_bytes) < header_end:
        raise ValueError(f"Weights archive entry has a truncated header: {name}")
    data = header_bytes
    # Version 3.0 headers are UTF-8 text while versions
    # 1.0 and 2.0 carry latin1: decoding a 3.0 header as
    # latin1 mangles its non-ASCII text (such as a
    # microsecond datetime unit) into a descr no stored
    # array carries.
    header_encoding = "utf-8" if major == 3 else "latin1"
    try:
        header_tree = ast.parse(
            data[header_start:header_end].decode(header_encoding).strip(), mode="eval"
        )
        # A header dict carrying the same key twice keeps
        # only the last value under a plain decode, so an
        # earlier shape or descr would vanish silently:
        # fail loudly instead of counting a shape the
        # header states twice.
        if isinstance(header_tree.body, ast.Dict):
            seen_keys: set[str] = set()
            for key_node in header_tree.body.keys:
                if isinstance(key_node, ast.Constant) and isinstance(
                    key_node.value, str
                ):
                    if key_node.value in seen_keys:
                        raise ValueError(
                            f"Weights archive entry has an invalid .npy header: {name}"
                        )
                    seen_keys.add(key_node.value)
        header = ast.literal_eval(header_tree)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    # A stored array's header states exactly its
    # descr, fortran_order and shape: a header missing
    # a field, carrying an extra one, or stating
    # fortran_order as a non-boolean names no stored
    # array, so counting its shape would report
    # parameters from a header nobody verified, as an
    # unknown descr kind would. Judged before the kind
    # decides the entry contributes zero, as the shape
    # is below.
    if set(header) != {"descr", "fortran_order", "shape"} or not isinstance(
        header["fortran_order"], bool
    ):
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    descr = header.get("descr")
    shape = header.get("shape")
    if not isinstance(shape, tuple):
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    # Every stored array states its shape the same way:
    # a boolean, text or structured entry with a
    # negative or non-integer dimension names no stored
    # array, so its shape is judged before its kind
    # decides it contributes zero, instead of returning
    # zero for a corrupt header a numeric entry would
    # fail.
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Weights archive entry has an invalid shape: {name}")
    # A structured dtype carries a list descr: its fields are
    # records, not plain numeric parameters, so a valid
    # structured descr contributes zero instead of failing
    # the whole archive count. A malformed field list
    # names no stored array, so it is judged before the
    # entry contributes zero, as its shape is above.
    def _drained_length() -> int:
        # Drain the payload in bounded chunks: the
        # stored length decides the truncation verdict
        # below, and draining an archive stream to its
        # end verifies its checksum, so a corrupt entry
        # fails instead of counting from its header
        # alone.
        total = len(header_bytes)
        while True:
            chunk = stream.read(65536)
            if not chunk:
                return total
            total += len(chunk)

    if isinstance(descr, list):
        packed_itemsize = _validate_structured_npy_descr(descr, name)
        drained_length = _drained_length()
        if packed_itemsize is not None:
            # A structured entry stores no parameters
            # either way, but its payload must still
            # hold the records its shape claims: a
            # payload shorter than the packed record
            # size times the element count is a corrupt
            # entry a numeric entry would fail, not an
            # array to wave through as zero, as its
            # descr and shape are already judged before
            # its kind decides it contributes zero.
            count = 1
            for dim in shape:
                count *= dim
            if drained_length < header_end + count * packed_itemsize:
                raise ValueError(
                    f"Weights archive entry has a truncated payload: {name}"
                )
        return 0
    if not isinstance(descr, str):
        raise ValueError(f"Weights archive entry has an invalid .npy header: {name}")
    # Only plain numeric arrays count as parameters;
    # boolean, datetime, object, text and void arrays
    # contribute zero once their descr is verified.
    kind, itemsize, subarray = _parse_npy_descr(descr, name)
    if itemsize is None:
        _drained_length()
        return 0
    count = subarray
    for dim in shape:
        count *= dim
    # The header alone must not inflate the count: a truncated
    # payload does not store the parameters its shape claims.
    # A non-numeric entry stores no parameters either way,
    # but its payload must still hold the elements its
    # shape claims: a truncated boolean or text payload
    # is a corrupt entry a numeric entry would fail, not
    # an array to wave through as zero, as its shape and
    # descr are already judged before its kind decides
    # it contributes zero.
    drained_length = _drained_length()
    if drained_length < header_end + count * itemsize:
        raise ValueError(f"Weights archive entry has a truncated payload: {name}")
    # A plain array stores exactly the bytes its shape
    # and element size state, so bytes past them are
    # stored data the shape does not claim: counting
    # the shape alone would wave a corrupt entry
    # through a verified count, as a truncated
    # payload fails. Structured records keep their
    # packed-minimum rule above because alignment
    # padding legitimately grows a record, and an
    # object array's pickled stream states no length
    # to verify against.
    if drained_length > header_end + count * itemsize:
        raise ValueError(f"Weights archive entry has an oversized payload: {name}")
    if kind not in _NUMERIC_NPY_KINDS:
        return 0
    # A complex element stores two real parameters (real and
    # imaginary parts), so it counts twice.
    if kind == "c":
        return count * 2
    return count


def count_parameters_in_npz_file(path: str | Path) -> int:
    """Count parameters stored as numeric arrays in one .npz weights file."""
    if not isinstance(path, (str, os.PathLike)) or not isinstance(
        os.fspath(path), str
    ):
        # A non-path argument is a caller error: name it
        # with the weights verdict instead of leaking a
        # raw TypeError from Path(), as the JSON weights
        # counter names its non-path argument.
        raise ValueError("Weights path must be a string or path")
    _reject_unencodable_path(os.fspath(path), "Weights path")
    weights_path = Path(path)
    try:
        with zipfile.ZipFile(weights_path) as archive:
            total = 0
            entries = 0
            seen: set[str] = set()
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                # Entry suffixes vary by writer: an uppercase
                # .NPY entry is still a stored array, not a
                # non-array entry.
                if not name.lower().endswith(".npy"):
                    raise ValueError(f"Weights archive contains a non-array entry: {name}")
                # A zip may carry the same entry name twice; the
                # stored array is one set of parameters, so a
                # duplicate name must not inflate the total.
                # Names differing only by letter case name the
                # same stored array on case-insensitive
                # extraction, so they dedupe the same way.
                # Canonically equivalent spellings no longer
                # fold into one another here: a decomposed
                # spelling impersonates its composed form
                # the way a lookalike letter does, so it is
                # rejected above instead of counting one
                # array's parameters under a name nobody
                # can match, as catalog ids reject it.
                # Invisible characters are
                # invisible in every listing, so an
                # entry name carrying one can
                # impersonate a clean name while
                # folding to a different key and
                # counting one array twice: reject
                # them instead of folding them away
                # silently, as catalog ids do.
                if any(
                    unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in name
                ):
                    raise ValueError(
                        f"Weights archive entry name must not contain invisible characters: {name}"
                    )
                # A blank-rendering character shows
                # as nothing in listings yet folds to
                # a different key, so it impersonates
                # the clean entry name and counts one
                # array twice, as an invisible
                # character does above.
                if any(_is_blank_rendering(char) for char in name):
                    raise ValueError(
                        f"Weights archive entry name must not contain blank-rendering characters: {name}"
                    )
                if _contains_unassigned_or_private_use(name):
                    # An unassigned or private-use character
                    # shows as a box or blank in listings yet
                    # compares as a different entry, as a
                    # blank-rendering character does above.
                    raise ValueError(f"Weights archive entry name must not contain unassigned or private-use characters: {name}")
                if _contains_orphan_mark(name):
                    # An orphan combining mark renders on a
                    # placeholder or vanishes in listings yet
                    # compares as a different entry the
                    # same way.
                    raise ValueError(f"Weights archive entry name must not contain orphan combining marks: {name}")
                # A Cyrillic lookalike letter reads
                # as the Latin letter or digit it
                # resembles in listings yet compares
                # as a different entry name, so it
                # impersonates the clean entry and
                # counts one array twice, as an
                # invisible character does above.
                if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in name):
                    raise ValueError(
                        f"Weights archive entry name must not contain Cyrillic lookalike impersonator characters: {name}"
                    )
                # A Greek lookalike letter reads as
                # the Latin letter it resembles in
                # listings yet compares as a different
                # entry name, so it impersonates the
                # clean entry the same way.
                if any(char in _GREEK_LOOKALIKE_LETTERS for char in name):
                    raise ValueError(
                        f"Weights archive entry name must not contain Greek lookalike impersonator characters: {name}"
                    )
                # A fullwidth letter or digit reads
                # as the ASCII letter or digit in
                # listings yet compares as a different
                # entry name, so it impersonates the
                # clean entry the same way.
                if _contains_fullwidth(name):
                    raise ValueError(
                        f"Weights archive entry name must not contain fullwidth impersonator characters: {name}"
                    )
                # A compatibility-folding form reads
                # as the plain spelling in listings
                # yet compares as a different entry
                # name, so it impersonates the clean
                # entry the same way.
                family = _compatibility_impostor_family(name)
                if family is not None:
                    raise ValueError(
                        f"Weights archive entry name must not contain {family} impersonator characters: {name}"
                    )
                family = _lookalike_letter_family(name)
                if family is not None:
                    # A lookalike letter reads as the plain
                    # Latin letter it resembles in listings yet
                    # compares as a different identity, so it
                    # impersonates the plain spelling the same
                    # way a compatibility-folding form does.
                    raise ValueError(
                        f"Weights archive entry name must not contain {family} impersonator characters: {name}"
                    )
                # A dot-shaped character reads as the dot
                # separator in listings yet compares as a
                # different entry name, so it impersonates
                # the clean entry and counts one array
                # twice, as a lookalike letter does above.
                # The plain dot in ".npy" stays valid:
                # only its lookalike forms are rejected.
                if _contains_dot_impostor(name):
                    raise ValueError(
                        f"Weights archive entry name must not contain dot impersonator characters: {name}"
                    )
                # A slash-shaped character reads as the
                # slash separator in listings yet compares
                # as a different entry name, so it
                # impersonates the clean entry the same
                # way. The plain slash separating archive
                # directories stays valid: only its
                # lookalike forms are rejected.
                if _contains_slash_impostor(name):
                    raise ValueError(
                        f"Weights archive entry name must not contain slash impersonator characters: {name}"
                    )
                # A dash-shaped character reads as the
                # hyphen separator in listings yet compares
                # as a different entry name, so it
                # impersonates the clean entry and counts one
                # array twice, as a slash impostor does
                # above. The plain hyphen-minus in entry
                # names stays valid: only its lookalike
                # forms are rejected.
                if _contains_dash_impostor(name):
                    raise ValueError(
                        f"Weights archive entry name must not contain dash impersonator characters: {name}"
                    )
                if _contains_underscore_impostor(name):
                    # A non-ASCII underscore reads as the
                    # separator underscore in listings yet
                    # compares as a different identity, so it
                    # impersonates the underscored spelling
                    # the same way a dash impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain underscore impersonator characters: {name}"
                    )
                if _contains_quote_impostor(name):
                    # A typographic quote reads as the quote
                    # character in listings yet compares as a
                    # different identity, so it impersonates
                    # the quoted spelling the same way an
                    # underscore impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain quote impersonator characters: {name}"
                    )
                if _contains_asterisk_impostor(name):
                    # An asterisk-shaped symbol reads as the glob
                    # wildcard in listings yet compares as a
                    # different identity, so it impersonates the
                    # wildcard spelling the same way a quote
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain asterisk impersonator characters: {name}"
                    )
                if _contains_parenthesis_impostor(name):
                    # A parenthesis-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way an asterisk
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain parenthesis impersonator characters: {name}"
                    )
                if _contains_bracket_impostor(name):
                    # A bracket-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way a parenthesis
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain bracket impersonator characters: {name}"
                    )
                if _contains_brace_impostor(name):
                    # A brace-shaped ornament reads as the expansion
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # expanded spelling the same way a bracket
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain brace impersonator characters: {name}"
                    )
                if _contains_angle_impostor(name):
                    # An angle-shaped ornament reads as the redirection
                    # bracket in listings yet compares as a
                    # different identity, so it impersonates the
                    # redirected spelling the same way a brace
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain angle impersonator characters: {name}"
                    )
                if _contains_colon_impostor(name):
                    # A colon-shaped character reads as the colon
                    # separator in listings yet compares as a
                    # different entry name, so it impersonates the
                    # clean entry the same way an angle impostor
                    # does. The plain colon stays valid: only its
                    # lookalike forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain colon impersonator characters: {name}"
                    )
                if _contains_semicolon_impostor(name):
                    # A semicolon-shaped character reads as the
                    # parameter separator in listings yet compares
                    # as a different entry name, so it impersonates
                    # the clean entry the same way a colon impostor
                    # does. The plain semicolon stays valid: only
                    # its lookalike forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain semicolon impersonator characters: {name}"
                    )
                if _contains_comma_impostor(name):
                    # A comma-shaped character reads as the list
                    # separator in listings yet compares as a
                    # different entry name, so it impersonates the
                    # clean entry the same way a semicolon impostor
                    # does. The plain comma stays valid: only its
                    # lookalike forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain comma impersonator characters: {name}"
                    )
                if _contains_pipe_impostor(name):
                    # A pipe-shaped character reads as the shell pipe
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the piped
                    # spelling the same way a semicolon impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain pipe impersonator characters: {name}"
                    )
                if _contains_tilde_impostor(name):
                    # A tilde-shaped character reads as the home
                    # directory marker in listings yet compares as a
                    # different identity, so it impersonates the
                    # tilded spelling the same way a pipe impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain tilde impersonator characters: {name}"
                    )
                if _contains_caret_impostor(name):
                    # A caret-shaped character reads as the pattern
                    # anchor in listings yet compares as a different
                    # identity, so it impersonates the anchored
                    # spelling the same way a tilde impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain caret impersonator characters: {name}"
                    )
                if _contains_hash_impostor(name):
                    # A hash-shaped character reads as the fragment
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the hashed spelling
                    # the same way a caret impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain hash impersonator characters: {name}"
                    )
                if _contains_ampersand_impostor(name):
                    # An ampersand-shaped character reads as the query
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # joined spelling the same way a hash impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain ampersand impersonator characters: {name}"
                    )
                if _contains_question_impostor(name):
                    # A question-shaped character reads as the query
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the questioned
                    # spelling the same way an ampersand impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain question impersonator characters: {name}"
                    )
                if _contains_exclamation_impostor(name):
                    # An exclamation-shaped character reads as the
                    # history expansion mark in listings yet compares
                    # as a different identity, so it impersonates the
                    # exclaimed spelling the same way a question
                    # impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain exclamation impersonator characters: {name}"
                    )
                if _contains_plus_impostor(name):
                    # A plus-shaped character reads as the joining
                    # mark in listings yet compares as a different
                    # identity, so it impersonates the joined spelling
                    # the same way an exclamation impostor does.
                    raise ValueError(
                        f"Weights archive entry name must not contain plus impersonator characters: {name}"
                    )
                if _contains_cross_impostor(name):
                    # A cross-shaped character reads as the letter x
                    # joining mark in listings yet compares as a
                    # different identity, so it impersonates the
                    # crossed spelling the same way a plus impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain cross impersonator characters: {name}"
                    )
                if _contains_division_impostor(name):
                    # A division-shaped character reads as the slash
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # divided spelling the same way a cross impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain division impersonator characters: {name}"
                    )
                if _contains_grave_impostor(name):
                    # A grave-shaped character reads as the shell
                    # substitution backtick in listings yet compares
                    # as a different identity, so it impersonates the
                    # quoted spelling the same way a division impostor
                    # does.
                    raise ValueError(
                        f"Weights archive entry name must not contain grave impersonator characters: {name}"
                    )
                if _contains_dollar_impostor(name):
                    # A dollar-shaped character reads as the currency
                    # marker in listings yet compares as a different
                    # entry name, so it impersonates the clean entry
                    # the same way a grave impostor does. The plain
                    # dollar sign stays valid: only its lookalike
                    # forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain dollar impersonator characters: {name}"
                    )
                if _contains_percent_impostor(name):
                    # A percent-shaped character reads as the format
                    # marker in listings yet compares as a different
                    # entry name, so it impersonates the clean entry
                    # the same way a dollar impostor does. The plain
                    # percent sign stays valid: only its lookalike
                    # forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain percent impersonator characters: {name}"
                    )
                if _contains_equals_impostor(name):
                    # An equals-shaped character reads as the
                    # assignment separator in listings yet compares
                    # as a different entry name, so it impersonates
                    # the clean entry the same way a percent impostor
                    # does. The plain equals sign stays valid: only
                    # its lookalike forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain equals impersonator characters: {name}"
                    )
                if _contains_at_impostor(name):
                    # An at-shaped character reads as the mention
                    # marker in listings yet compares as a different
                    # entry name, so it impersonates the clean entry
                    # the same way an equals impostor does. The plain
                    # commercial at stays valid: only its lookalike
                    # forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain at-sign impersonator characters: {name}"
                    )
                if _contains_backslash_impostor(name):
                    # A backslash-shaped character reads as the path
                    # separator in listings yet compares as a
                    # different entry name, so it impersonates the
                    # clean entry the same way an at-sign impostor
                    # does. The plain backslash stays valid: only its
                    # lookalike forms are rejected.
                    raise ValueError(
                        f"Weights archive entry name must not contain backslash impersonator characters: {name}"
                    )
                # A non-plain-space whitespace character
                # renders as a plain space in listings yet
                # compares as a different entry name, so it
                # impersonates the clean entry the same way
                # a slash impostor does. Plain spaces stay
                # valid: entry names may carry them.
                if any(char.isspace() and char != " " for char in name):
                    raise ValueError(
                        f"Weights archive entry name must not contain whitespace impersonator characters: {name}"
                    )
                # A decomposed spelling renders as the
                # composed spelling in listings yet compares
                # as a different entry name, so it
                # impersonates the clean entry the same way
                # a whitespace impostor does.
                if _contains_decomposed(name):
                    raise ValueError(
                        f"Weights archive entry name must not contain decomposed impersonator characters: {name}"
                    )
                folded_name = unicodedata.normalize("NFC", name).casefold()
                if folded_name in seen:
                    continue
                seen.add(folded_name)
                entries += 1
                try:
                    with archive.open(name) as stream:
                        total += _count_npy_stream(stream, name)
                except (
                    RuntimeError,
                    zipfile.BadZipFile,
                    EOFError,
                    NotImplementedError,
                    zlib.error,
                ) as exc:
                    # An encrypted or corrupt entry cannot be
                    # counted: fail by entry name instead of
                    # leaking a raw zip error as the verdict.
                    raise ValueError(
                        f"Weights archive entry cannot be read: {name}"
                    ) from exc
            if entries == 0:
                # An archive with no array entries stores
                # no weights: reporting zero would hide a
                # broken or empty weights file behind a
                # plausible-looking count.
                raise ValueError(
                    f"Weights archive contains no array entries: {weights_path}"
                )
            if total == 0:
                # An archive whose arrays store no numeric
                # parameters (only boolean, structured or
                # zero-size arrays) stores no weights:
                # reporting zero would hide a broken weights
                # file behind a plausible-looking count, as
                # with a zero-leaf JSON weights file.
                raise ValueError(
                    f"Weights archive contains no numeric parameters: {weights_path}"
                )
            return total
    except OSError as exc:
        raise ValueError(f"Cannot read weights file: {exc}") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Weights file must be a valid .npz archive: {weights_path}") from exc


def count_parameters_in_paths(paths: list[str | Path] | tuple[str | Path, ...]) -> dict[str, Any]:
    """Count parameters across stored weights files, reporting missing files.

    JSON files are counted by numeric leaves and .npz files by stored
    numeric array elements. The same file listed more than once is
    counted once, so a duplicated path cannot inflate the total.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, (list, tuple)):
        # A bare string is one path, not a list of them:
        # iterating it character by character would report
        # single letters as missing files behind a
        # plausible-looking zero total.
        raise ValueError("Weights paths must be a list of file paths")
    if not paths:
        # No weights files at all stores no count:
        # reporting zero would hide a caller error
        # behind a plausible-looking total, as with an
        # empty catalog.
        raise ValueError("At least one weights path is required")
    per_file: dict[str, int] = {}
    missing: list[str] = []
    seen: set[tuple[int, int]] = set()
    seen_missing: set[str] = set()
    for raw_path in paths:
        if not isinstance(raw_path, (str, os.PathLike)) or not isinstance(
            os.fspath(raw_path), str
        ):
            # A non-path item is a caller error: name it
            # as a ValueError instead of leaking a raw
            # TypeError from Path().
            raise ValueError(f"Weights path must be a string or path: {raw_path!r}")
        _reject_unencodable_path(os.fspath(raw_path), "Weights path")
        path = Path(raw_path)
        if path.is_dir():
            # A directory is not a missing file: naming it
            # as missing hides a caller error behind a
            # plausible-looking gap in the count.
            raise ValueError(f"Weights path is a directory, not a file: {path}")
        if path.exists() and not path.is_file():
            # An existing FIFO, device or socket is not
            # a missing weights file either: naming it
            # as missing hides the caller error behind
            # the same plausible-looking gap. A broken
            # symlink names no existing path and stays
            # missing below.
            raise ValueError(f"Weights path is not a file: {path}")
        if not path.is_file():
            # A missing file listed twice is one missing
            # file, not two: report each missing path once.
            # Spellings that name the same file ("./w.json"
            # beside "w.json") are one missing file too, so
            # dedupe on the resolved spelling. A ".."
            # segment names the same file as well
            # ("sub/../w.json"), and a symlinked parent
            # directory does too ("link/w.json" beside
            # "real/w.json"), so resolve both away.
            missing_key = os.path.realpath(str(path))
            if missing_key not in seen_missing:
                seen_missing.add(missing_key)
                missing.append(str(path))
            continue
        # Dedupe on the stored file itself, not its
        # spelling: a hard link or symlink naming the
        # same weights file is one set of parameters,
        # and counting it twice would inflate the total.
        file_stat = path.stat()
        identity = (file_stat.st_dev, file_stat.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        suffix = path.suffix.lower()
        if suffix == ".npz":
            per_file[str(path)] = count_parameters_in_npz_file(path)
        elif suffix == ".npy":
            # A standalone .npy weights file counts like an
            # .npz entry, by its stored numeric elements.
            try:
                with path.open("rb") as stream:
                    count = _count_npy_stream(stream, path.name)
            except OSError as exc:
                raise ValueError(f"Cannot read weights file: {exc}") from exc
            if count == 0:
                # A standalone array with no numeric
                # parameters stores no weights: reporting
                # zero would hide a broken weights file
                # behind a plausible-looking count.
                raise ValueError(f"Weights file contains no numeric parameters: {path}")
            per_file[str(path)] = count
        elif suffix in ("", ".json"):
            per_file[str(path)] = count_parameters_in_json_file(path)
        else:
            # An unsupported weights format must fail by name,
            # not as a misleading JSON parse error: a binary
            # weights file is not a JSON file that is corrupt.
            raise ValueError(f"Unsupported weights file type: {path}")
    return {
        "current_parameters": sum(per_file.values()),
        "per_file": per_file,
        "missing": missing,
        "counting_rule": (
            "Numeric leaves in stored JSON weights files (excluding booleans) "
            "plus numeric array elements in stored .npz and .npy weights "
            "files; each file counted once."
        ),
    }


def count_catalog_parameters(path: str | Path) -> dict[str, Any]:
    """Sum ``parameter_count`` values from a model catalog JSON file.

    Catalogs such as Gravion AI's ``models.json`` record each model's
    parameter count as computed from its stored weights, which can differ
    from a raw numeric-leaf count of sparse weight files.
    """
    if not isinstance(path, (str, os.PathLike)) or not isinstance(
        os.fspath(path), str
    ):
        # A non-path argument is a caller error: name it
        # with the catalog verdict instead of leaking a
        # raw TypeError from Path(), as the weights
        # counters name their non-path arguments.
        raise ValueError("Catalog path must be a string or path")
    _reject_unencodable_path(os.fspath(path), "Catalog path")
    catalog_path = Path(path)
    try:
        # A FIFO read blocks forever waiting for a
        # writer: only a regular file can be a
        # catalog, as with the weights loader. A
        # missing path still fails at stat with the
        # cannot-read verdict below.
        if not stat.S_ISREG(catalog_path.stat().st_mode):
            raise ValueError(
                f"Catalog is not a regular file: {catalog_path}"
            )
        decoded = json.loads(
            catalog_path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except OSError as exc:
        raise ValueError(f"Cannot read catalog file: {exc}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Catalog file must contain valid JSON: {catalog_path}") from exc
    except RecursionError as exc:
        # A catalog nested past the decoder limit must
        # fail with the catalog verdict, not leak a
        # RecursionError crash, as with weights JSON.
        raise ValueError(f"Catalog file must contain valid JSON: {catalog_path}") from exc
    except ValueError as exc:
        # An integer past the int-from-string digit
        # limit fails the decode with that raw limit
        # error, naming no file, as in the weights
        # counter: the catalog verdict names it, while
        # a repeated key keeps its own verdict above.
        if str(exc).startswith("JSON object repeats key"):
            raise
        raise ValueError(
            f"Catalog file must contain valid JSON: {catalog_path}"
        ) from exc
    models = decoded.get("models", decoded) if isinstance(decoded, dict) else decoded
    if not isinstance(models, list):
        raise ValueError("Catalog must contain a list of models")
    if not models:
        # An empty catalog stores no model counts:
        # reporting zero would hide a broken or empty
        # catalog behind a plausible-looking total, as
        # with an empty weights archive.
        raise ValueError("Catalog contains no models")
    total = 0
    counted = 0
    seen_ids: set[tuple[str, str]] = set()
    missing_count: list[str] = []
    missing_id: list[str] = []
    for model in models:
        # Track ids across every entry, counted or not:
        # the same id listed once with a count and once
        # without is still one model listed twice, and
        # the duplicate must not hide behind the
        # missing-count report.
        if isinstance(model, dict):
            entry_id = model.get("id")
            # Ids fold the way intent names and case ids
            # fold: whitespace runs and canonically
            # equivalent spellings name one model, so
            # "web  search" beside "web search" (or a
            # decomposed accent beside its composed form)
            # must not disguise a duplicate and
            # double-count its parameters.
            if isinstance(entry_id, str):
                # Invisible characters are
                # invisible in every listing, so an id
                # carrying one can impersonate a clean
                # id while folding to a different key
                # and double-counting its parameters:
                # reject them instead of folding them
                # away silently, as intent names do.
                if any(
                    unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
                    for char in entry_id
                ):
                    raise ValueError(
                        "Catalog model id must not contain invisible characters"
                    )
                # A blank-rendering character shows
                # as nothing in listings yet folds to
                # a different key, so it impersonates
                # the clean id and double-counts its
                # parameters, as an invisible
                # character does above.
                if any(_is_blank_rendering(char) for char in entry_id):
                    raise ValueError(
                        "Catalog model id must not contain blank-rendering characters"
                    )
                if _contains_unassigned_or_private_use(entry_id):
                    # An unassigned or private-use character
                    # shows as a box or blank in listings yet
                    # compares as a different model, as a
                    # blank-rendering character does above.
                    raise ValueError("Catalog model id must not contain unassigned or private-use characters")
                if _contains_orphan_mark(entry_id):
                    # An orphan combining mark renders on a
                    # placeholder or vanishes in listings yet
                    # compares as a different model the
                    # same way.
                    raise ValueError("Catalog model id must not contain orphan combining marks")
                # A Cyrillic lookalike letter reads
                # as the Latin letter or digit it
                # resembles in listings yet compares
                # as a different id, so it impersonates
                # the clean id and double-counts its
                # parameters, as an invisible
                # character does above.
                if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in entry_id):
                    raise ValueError(
                        "Catalog model id must not contain Cyrillic lookalike impersonator characters"
                    )
                # A Greek lookalike letter reads as
                # the Latin letter it resembles in
                # listings yet compares as a different
                # id, so it impersonates the clean id
                # the same way.
                if any(char in _GREEK_LOOKALIKE_LETTERS for char in entry_id):
                    raise ValueError(
                        "Catalog model id must not contain Greek lookalike impersonator characters"
                    )
                # A fullwidth letter or digit reads
                # as the ASCII letter or digit in
                # listings yet compares as a different
                # id, so it impersonates the clean id
                # and double-counts its parameters,
                # as an invisible character does above.
                if _contains_fullwidth(entry_id):
                    raise ValueError(
                        "Catalog model id must not contain fullwidth impersonator characters"
                    )
                # A compatibility-folding form reads
                # as the plain spelling in listings
                # yet compares as a different id, so
                # it impersonates the clean id and
                # double-counts its parameters, as an
                # invisible character does above.
                family = _compatibility_impostor_family(entry_id)
                if family is not None:
                    raise ValueError(
                        f"Catalog model id must not contain {family} impersonator characters"
                    )
                family = _lookalike_letter_family(entry_id)
                if family is not None:
                    # A lookalike letter reads as the plain
                    # Latin letter it resembles in listings yet
                    # compares as a different identity, so it
                    # impersonates the plain spelling the same
                    # way a compatibility-folding form does.
                    raise ValueError(
                        f"Catalog model id must not contain {family} impersonator characters"
                    )
                if _contains_dot_impostor(entry_id):
                    # A dot-shaped character reads as the dot
                    # separator in listings yet compares as a
                    # different id, so it impersonates the
                    # clean id and double-counts its
                    # parameters the same way a lookalike
                    # letter does.
                    raise ValueError(
                        "Catalog model id must not contain dot impersonator characters"
                    )
                if _contains_slash_impostor(entry_id):
                    # A slash-shaped character reads as the
                    # slash separator in listings yet compares
                    # as a different id, so it impersonates the
                    # clean id and double-counts its parameters
                    # the same way a dot impostor does.
                    raise ValueError(
                        "Catalog model id must not contain slash impersonator characters"
                    )
                if _contains_dash_impostor(entry_id):
                    # A dash-shaped character reads as the
                    # hyphen separator in listings yet compares
                    # as a different id, so it impersonates the
                    # clean id and double-counts its parameters
                    # the same way a slash impostor does.
                    raise ValueError(
                        "Catalog model id must not contain dash impersonator characters"
                    )
                if _contains_underscore_impostor(entry_id):
                    # A non-ASCII underscore reads as the
                    # separator underscore in listings yet
                    # compares as a different identity, so it
                    # impersonates the underscored spelling
                    # the same way a dash impostor does.
                    raise ValueError(
                        "Catalog model id must not contain underscore impersonator characters"
                    )
                if _contains_quote_impostor(entry_id):
                    # A typographic quote reads as the quote
                    # character in listings yet compares as a
                    # different identity, so it impersonates
                    # the quoted spelling the same way an
                    # underscore impostor does.
                    raise ValueError(
                        "Catalog model id must not contain quote impersonator characters"
                    )
                if _contains_asterisk_impostor(entry_id):
                    # An asterisk-shaped symbol reads as the glob
                    # wildcard in listings yet compares as a
                    # different identity, so it impersonates the
                    # wildcard spelling the same way a quote
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain asterisk impersonator characters"
                    )
                if _contains_parenthesis_impostor(entry_id):
                    # A parenthesis-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way an asterisk
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain parenthesis impersonator characters"
                    )
                if _contains_bracket_impostor(entry_id):
                    # A bracket-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way a parenthesis
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain bracket impersonator characters"
                    )
                if _contains_brace_impostor(entry_id):
                    # A brace-shaped ornament reads as the expansion
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # expanded spelling the same way a bracket
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain brace impersonator characters"
                    )
                if _contains_angle_impostor(entry_id):
                    # An angle-shaped ornament reads as the redirection
                    # bracket in listings yet compares as a
                    # different identity, so it impersonates the
                    # redirected spelling the same way a brace
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain angle impersonator characters"
                    )
                if _contains_colon_impostor(entry_id):
                    # A colon-shaped character reads as the port
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # colon spelling the same way an angle impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain colon impersonator characters"
                    )
                if _contains_semicolon_impostor(entry_id):
                    # A semicolon-shaped character reads as the
                    # parameter separator in listings yet compares
                    # as a different identity, so it impersonates
                    # the semicolon spelling the same way a colon
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain semicolon impersonator characters"
                    )
                if _contains_comma_impostor(entry_id):
                    # A comma-shaped character reads as the list
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # comma spelling the same way an angle impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain comma impersonator characters"
                    )
                if _contains_pipe_impostor(entry_id):
                    # A pipe-shaped character reads as the shell pipe
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the piped
                    # spelling the same way an angle impostor does.
                    raise ValueError(
                        "Catalog model id must not contain pipe impersonator characters"
                    )
                if _contains_tilde_impostor(entry_id):
                    # A tilde-shaped character reads as the home
                    # directory marker in listings yet compares as a
                    # different identity, so it impersonates the
                    # tilded spelling the same way a pipe impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain tilde impersonator characters"
                    )
                if _contains_caret_impostor(entry_id):
                    # A caret-shaped character reads as the pattern
                    # anchor in listings yet compares as a different
                    # identity, so it impersonates the anchored
                    # spelling the same way a tilde impostor does.
                    raise ValueError(
                        "Catalog model id must not contain caret impersonator characters"
                    )
                if _contains_hash_impostor(entry_id):
                    # A hash-shaped character reads as the fragment
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the hashed spelling
                    # the same way a caret impostor does.
                    raise ValueError(
                        "Catalog model id must not contain hash impersonator characters"
                    )
                if _contains_ampersand_impostor(entry_id):
                    # An ampersand-shaped character reads as the query
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # joined spelling the same way a hash impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain ampersand impersonator characters"
                    )
                if _contains_question_impostor(entry_id):
                    # A question-shaped character reads as the query
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the questioned
                    # spelling the same way an ampersand impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain question impersonator characters"
                    )
                if _contains_exclamation_impostor(entry_id):
                    # An exclamation-shaped character reads as the
                    # history expansion mark in listings yet compares
                    # as a different identity, so it impersonates the
                    # exclaimed spelling the same way a question
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain exclamation impersonator characters"
                    )
                if _contains_plus_impostor(entry_id):
                    # A plus-shaped character reads as the joining
                    # mark in listings yet compares as a different
                    # identity, so it impersonates the joined spelling
                    # the same way an exclamation impostor does.
                    raise ValueError(
                        "Catalog model id must not contain plus impersonator characters"
                    )
                if _contains_cross_impostor(entry_id):
                    # A cross-shaped character reads as the letter x
                    # joining mark in listings yet compares as a
                    # different identity, so it impersonates the
                    # crossed spelling the same way a plus impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain cross impersonator characters"
                    )
                if _contains_division_impostor(entry_id):
                    # A division-shaped character reads as the slash
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # divided spelling the same way a cross impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain division impersonator characters"
                    )
                if _contains_grave_impostor(entry_id):
                    # A grave-shaped character reads as the shell
                    # substitution backtick in listings yet compares
                    # as a different identity, so it impersonates the
                    # quoted spelling the same way a division impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain grave impersonator characters"
                    )
                if _contains_dollar_impostor(entry_id):
                    # A dollar-shaped character reads as the currency
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the dollar spelling
                    # the same way a grave impostor does.
                    raise ValueError(
                        "Catalog model id must not contain dollar impersonator characters"
                    )
                if _contains_percent_impostor(entry_id):
                    # A percent-shaped character reads as the format
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the percent spelling
                    # the same way a dollar impostor does.
                    raise ValueError(
                        "Catalog model id must not contain percent impersonator characters"
                    )
                if _contains_equals_impostor(entry_id):
                    # An equals-shaped character reads as the
                    # assignment separator in listings yet compares as
                    # a different identity, so it impersonates the
                    # assigned spelling the same way a percent
                    # impostor does.
                    raise ValueError(
                        "Catalog model id must not contain equals impersonator characters"
                    )
                if _contains_at_impostor(entry_id):
                    # An at-shaped character reads as the mention
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the mentioned
                    # spelling the same way an equals impostor does.
                    raise ValueError(
                        "Catalog model id must not contain at-sign impersonator characters"
                    )
                if _contains_backslash_impostor(entry_id):
                    # A backslash-shaped character reads as the path
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # pathed spelling the same way an at-sign impostor
                    # does.
                    raise ValueError(
                        "Catalog model id must not contain backslash impersonator characters"
                    )
                if any(char.isspace() and char != " " for char in entry_id):
                    # A non-plain-space whitespace character
                    # renders as a plain space in listings yet
                    # compares as a different id, so it
                    # impersonates the clean id and
                    # double-counts its parameters the same way
                    # a slash impostor does. Plain spaces stay
                    # valid: multi-word ids use them.
                    raise ValueError(
                        "Catalog model id must not contain whitespace impersonator characters"
                    )
                if _contains_decomposed(entry_id):
                    # A decomposed spelling renders as the
                    # composed spelling in listings yet compares
                    # as a different id, so it impersonates the
                    # clean id and double-counts its parameters
                    # the same way a whitespace impostor does.
                    raise ValueError(
                        "Catalog model id must not contain decomposed impersonator characters"
                    )
                normalized_entry_id = " ".join(
                    unicodedata.normalize("NFC", entry_id).split()
                ).casefold()
                dedupe_key = ("id", normalized_entry_id) if normalized_entry_id else None
                display_id = normalized_entry_id
            elif entry_id is not None:
                # A non-string id still names one model:
                # the same value listed twice is one
                # model listed twice, and skipping it
                # here would double-count its parameters
                # behind the missing-id report. Key it
                # by type and value so 7 and "7" stay
                # distinct ids.
                dedupe_key = ("value", f"{type(entry_id).__name__}:{entry_id!r}")
                display_id = repr(entry_id)
            else:
                dedupe_key = None
                display_id = ""
            if dedupe_key is not None:
                if dedupe_key in seen_ids:
                    raise ValueError(f"Catalog lists model id twice: {display_id}")
                seen_ids.add(dedupe_key)
        if not isinstance(model, dict) or "parameter_count" not in model:
            # A model without a recorded count understates the
            # catalog total if skipped silently: name it so the
            # gap is visible instead of hidden in the sum. An
            # entry with no usable id is still a gap, so it is
            # named "<unnamed>" instead of vanishing.
            name = model.get("id") if isinstance(model, dict) else None
            # A whitespace-only id names no model: report
            # it as "<unnamed>", as the duplicate check
            # below already treats it, instead of listing
            # blank space as a model name. A non-string id
            # still names one model (the duplicate check
            # keys it by type and value), so name it by
            # its repr instead of hiding which entry
            # lacks a count behind "<unnamed>".
            if isinstance(name, str) and name.strip():
                # Name the gap by the folded id, as the
                # duplicate check names it: a stripped
                # spelling would report "Web  Search"
                # here while every other report calls
                # the same model "web search".
                missing_count.append(
                    " ".join(unicodedata.normalize("NFC", name).split()).casefold()
                )
            elif name is not None and not isinstance(name, str):
                missing_count.append(repr(name))
            else:
                missing_count.append("<unnamed>")
            continue
        # Duplicate ids were rejected above across every
        # entry; here only the unnamed case remains. Ids
        # compare folded (whitespace runs collapsed,
        # canonically equivalent spellings unified, case
        # folded), so padding or letter case cannot
        # disguise a duplicate, and a whitespace-only id
        # names no model.
        model_id = model.get("id")
        normalized_id = (
            " ".join(unicodedata.normalize("NFC", model_id).split()).casefold()
            if isinstance(model_id, str)
            else ""
        )
        if not normalized_id:
            # A counted entry with no usable id cannot be
            # deduped, so a duplicated unnamed entry could
            # inflate the total invisibly: name the gap.
            # A non-string id still names one model (the
            # duplicate check keys it by type and value),
            # so name it by its repr, as missing-count
            # entries do, instead of hiding it behind
            # "<unnamed>" beside truly unnamed entries.
            if model_id is not None and not isinstance(model_id, str):
                missing_id.append(repr(model_id))
            else:
                missing_id.append("<unnamed>")
        value = model["parameter_count"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Catalog parameter_count values must be non-negative integers")
        if value == 0:
            # A counted model with zero parameters stores
            # no weights: counting it would present a
            # broken entry as a verified model, as with a
            # zero-leaf weights file.
            raise ValueError("Catalog parameter_count values must be positive for counted models")
        total += value
        counted += 1
    if counted == 0:
        # A catalog where every model lacks a count
        # stores no verified total: reporting zero
        # would hide the gap behind a plausible-looking
        # sum, so the missing models are named in the
        # failure instead.
        raise ValueError(
            "Catalog contains no counted models: "
            + ", ".join(missing_count)
        )
    return {
        "catalog_parameters": total,
        "models_counted": counted,
        "models_missing_count": missing_count,
        "models_missing_id": missing_id,
        "counting_rule": "Sum of parameter_count values recorded in the catalog.",
    }


def _storage_gb(parameters: int, bytes_per_parameter: float) -> float:
    # Decide the storage figure on the exact stored
    # count, as the gates decide on exact scores:
    # multiplying through floats first rounds a count
    # past float precision before the division, and a
    # target past float range raises OverflowError
    # instead of the planning verdict below.
    exact_gb = (
        Fraction(parameters) * Fraction(bytes_per_parameter) / 1_000_000_000
    )
    try:
        return round(float(exact_gb), 3)
    except OverflowError as exc:
        raise ValueError(
            "target_parameters is too large to plan storage for"
        ) from exc


def capacity_plan(
    target_parameters: int = DEFAULT_TARGET_PARAMETERS,
    current_parameters: int = 0,
) -> dict[str, Any]:
    """Plan storage and training memory for a parameter target.

    The target is a planning goal only. This function never claims that the
    target weights already exist; ``current_parameters`` must come from an
    actual count of stored weights.
    """
    if isinstance(target_parameters, bool) or not isinstance(target_parameters, int) or target_parameters <= 0:
        raise ValueError("target_parameters must be a positive integer")
    if isinstance(current_parameters, bool) or not isinstance(current_parameters, int) or current_parameters < 0:
        raise ValueError("current_parameters must be a non-negative integer")
    try:
        str(current_parameters)
    except ValueError as exc:
        # A current count past the int-to-string digit
        # limit is quoted verbatim in the plan, so no
        # log or report write can encode it: name the
        # oversized count here, as the compact report
        # names an oversized count, instead of handing
        # back a plan that only fails when written. A
        # large clean count still plans.
        raise ValueError("current_parameters is too large") from exc

    milestones = []
    for milestone in _MILESTONES:
        if milestone <= target_parameters:
            milestones.append(
                {
                    "parameters": milestone,
                    "fp16_storage_gb": _storage_gb(milestone, 2),
                    "int8_storage_gb": _storage_gb(milestone, 1),
                    "int4_storage_gb": _storage_gb(milestone, 0.5),
                    "reached": current_parameters >= milestone,
                }
            )

    return {
        "target_parameters": target_parameters,
        "current_parameters": current_parameters,
        "gap_parameters": max(target_parameters - current_parameters, 0),
        "target_reached": current_parameters >= target_parameters,
        "storage_gb": {
            "fp16": _storage_gb(target_parameters, 2),
            "int8": _storage_gb(target_parameters, 1),
            "int4": _storage_gb(target_parameters, 0.5),
        },
        # Mixed-precision Adam estimate: fp16 weights + fp16 gradients +
        # fp32 master weights + two fp32 Adam moments = 16 bytes/parameter.
        "training_memory_gb_estimate": _storage_gb(target_parameters, 16),
        "milestones": milestones,
        "notice": (
            "Capacity plan only: the target weights do not exist until they are "
            "trained and counted from stored weight files."
        ),
    }
