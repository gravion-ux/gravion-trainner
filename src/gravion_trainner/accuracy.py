from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from typing import Any

_EXPECTED_FIELDS = ("expected_intent", "intent", "expected_route", "route", "module")
_PREDICTED_FIELDS = ("predicted_intent", "predicted_route", "predicted", "prediction")


def _is_blank_rendering(char: str) -> bool:
    # Variation selectors, the combining grapheme
    # joiner and filler letters render as nothing
    # (or only restyle a neighbour) yet carry mark
    # or letter categories, so the invisible
    # category checks below never see them: a label
    # carrying one shows as the clean spelling in
    # listings while comparing as a different intent,
    # as project identities already reject them.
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
    # yet compares as a different intent, so it
    # impersonates the dotted spelling the same
    # way a fullwidth letter does.
    return any(char in "\u2024\u3002\ufe52\uff0e\uff61" for char in value)


def _contains_slash_impostor(value: str) -> bool:
    # A fullwidth solidus, fraction or division
    # slash, box-drawing diagonal or slash operator
    # reads as the slash separator in listings yet
    # compares as a different intent, so it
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
    # intent, so it impersonates the hyphenated
    # spelling the same way a slash impostor does:
    # hyphen, non-breaking hyphen, figure dash,
    # en dash, em dash, horizontal bar, two-em and
    # three-em dashes, small em dash, small hyphen
    # and fullwidth hyphen-minus are all dash
    # punctuation. The minus sign is a math symbol,
    # not dash punctuation, and the hyphen bullet
    # is other punctuation, so both are named
    # explicitly.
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
    # horizontal, double-colon-equal and two or
    # three consecutive equals forms are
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
    # different intent, so it impersonates the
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


# Cyrillic letters that read as the Latin
# letter or digit they resemble in listings
# yet compare as a different identity, so a
# label carrying one impersonates the clean
# spelling instead of naming one intent.
# Only the letters that look like Latin
# letters or digits are listed; other
# Cyrillic letters stay valid.
_CYRILLIC_LOOKALIKE_LETTERS = (
    "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
    "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
    "\u0455\u0456\u0458\u04bb\u0501"
)

# Greek letters that read as the Latin
# letter they resemble in listings yet
# compare as a different identity, so a
# label carrying one impersonates the clean
# spelling the same way. Only the letters
# that look like Latin letters are listed;
# other Greek letters stay valid.
_GREEK_LOOKALIKE_LETTERS = (
    "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"
    "\u03b1\u03b3\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c0\u03c1\u03c4\u03c5\u03c7\u03c9"
)


def _first_text(record: dict[str, Any], fields: tuple[str, ...], label: str) -> str | None:
    # The aliases name one label: two aliases carrying
    # different values state two labels for one record,
    # and silently keeping the first would score the
    # record against a label its author may not have
    # meant, as with disagreeing dataset intent fields.
    # Aliases agreeing once case and spacing fold are
    # one label stated twice; a blank alias still falls
    # through to a stated one.
    stated: set[str] = set()
    chosen: str | None = None
    for field in fields:
        value = record.get(field)
        if value is not None and not isinstance(value, str):
            # A stated label that is not a string is
            # malformed, not absent: ignoring it would
            # score the record on its fallback score or
            # correct flag instead of the label its
            # author stated, as a non-string dataset
            # intent is rejected at load time.
            raise ValueError(f"{label} must be a string")
        if isinstance(value, str) and value.strip():
            if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value):
                # A label is an identity matched across
                # records and reports: an invisible
                # character splits one intent into two
                # groups nobody can tell apart in a
                # listing, as with dataset intents.
                raise ValueError(f"{label} must not contain invisible characters")
            if any(_is_blank_rendering(char) for char in value):
                # A blank-rendering character shows as
                # nothing in listings yet compares as a
                # different intent, so it splits one
                # intent into two groups the same way
                # an invisible character does.
                raise ValueError(f"{label} must not contain blank-rendering characters")
            if _contains_unassigned_or_private_use(value):
                # An unassigned or private-use character
                # shows as a box or blank in listings yet
                # compares as a different intent, as a
                # blank-rendering character does above.
                raise ValueError(f"{label} must not contain unassigned or private-use characters")
            if _contains_orphan_mark(value):
                # An orphan combining mark renders on a
                # placeholder or vanishes in listings yet
                # compares as a different intent the
                # same way.
                raise ValueError(f"{label} must not contain orphan combining marks")
            if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in value):
                # A Cyrillic lookalike letter reads as
                # the Latin letter or digit it resembles
                # in listings yet compares as a different
                # intent, so it splits one intent into
                # two groups the same way.
                raise ValueError(f"{label} must not contain Cyrillic lookalike impersonator characters")
            if any(char in _GREEK_LOOKALIKE_LETTERS for char in value):
                # A Greek lookalike letter reads as the
                # Latin letter it resembles in listings
                # yet compares as a different intent, so
                # it splits one intent into two groups
                # the same way.
                raise ValueError(f"{label} must not contain Greek lookalike impersonator characters")
            if _contains_fullwidth(value):
                # A fullwidth letter or digit reads as
                # the ASCII letter or digit in listings
                # yet compares as a different intent, so
                # it splits one intent into two groups
                # the same way.
                raise ValueError(f"{label} must not contain fullwidth impersonator characters")
            family = _compatibility_impostor_family(value)
            if family is not None:
                # A compatibility-folding form reads as
                # the plain spelling in listings yet
                # compares as a different intent, so it
                # splits one intent into two groups the
                # same way.
                raise ValueError(f"{label} must not contain {family} impersonator characters")
            family = _lookalike_letter_family(value)
            if family is not None:
                # A lookalike letter reads as the plain
                # Latin letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a compatibility-folding form does.
                raise ValueError(
                    f"{label} must not contain {family} impersonator characters"
                )
            if _contains_dot_impostor(value):
                # A dot-shaped character reads as the dot
                # separator in listings yet compares as a
                # different intent, so it splits one intent
                # into two groups the same way a lookalike
                # letter does.
                raise ValueError(f"{label} must not contain dot impersonator characters")
            if _contains_slash_impostor(value):
                # A slash-shaped character reads as the
                # slash separator in listings yet compares
                # as a different intent, so it splits one
                # intent into two groups the same way a
                # dot impostor does.
                raise ValueError(f"{label} must not contain slash impersonator characters")
            if _contains_dash_impostor(value):
                # A dash-shaped character reads as the
                # hyphen separator in listings yet compares
                # as a different intent, so it splits one
                # intent into two groups the same way a
                # slash impostor does.
                raise ValueError(f"{label} must not contain dash impersonator characters")
            if _contains_underscore_impostor(value):
                # A non-ASCII underscore reads as the
                # separator underscore in listings yet
                # compares as a different identity, so it
                # impersonates the underscored spelling
                # the same way a dash impostor does.
                raise ValueError(f"{label} must not contain underscore impersonator characters")
            if _contains_quote_impostor(value):
                # A typographic quote reads as the quote
                # character in listings yet compares as a
                # different identity, so it impersonates
                # the quoted spelling the same way an
                # underscore impostor does.
                raise ValueError(f"{label} must not contain quote impersonator characters")
            if _contains_asterisk_impostor(value):
                # An asterisk-shaped symbol reads as the glob
                # wildcard in listings yet compares as a
                # different identity, so it impersonates the
                # wildcard spelling the same way a quote
                # impostor does.
                raise ValueError(f"{label} must not contain asterisk impersonator characters")
            if _contains_parenthesis_impostor(value):
                # A parenthesis-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way an asterisk
                # impostor does.
                raise ValueError(f"{label} must not contain parenthesis impersonator characters")
            if _contains_bracket_impostor(value):
                # A bracket-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way a parenthesis
                # impostor does.
                raise ValueError(f"{label} must not contain bracket impersonator characters")
            if _contains_brace_impostor(value):
                # A brace-shaped ornament reads as the expansion
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # expanded spelling the same way a bracket
                # impostor does.
                raise ValueError(f"{label} must not contain brace impersonator characters")
            if _contains_angle_impostor(value):
                # An angle-shaped ornament reads as the redirection
                # bracket in listings yet compares as a
                # different identity, so it impersonates the
                # redirected spelling the same way a brace
                # impostor does.
                raise ValueError(f"{label} must not contain angle impersonator characters")
            if _contains_colon_impostor(value):
                # A colon-shaped character reads as the colon
                # separator in listings yet compares as a different
                # intent, so it splits one intent into two groups the
                # same way an angle impostor does.
                raise ValueError(f"{label} must not contain colon impersonator characters")
            if _contains_semicolon_impostor(value):
                # A semicolon-shaped character reads as the parameter
                # separator in listings yet compares as a different
                # intent, so it splits one intent into two groups the
                # same way a colon impostor does.
                raise ValueError(f"{label} must not contain semicolon impersonator characters")
            if _contains_comma_impostor(value):
                # A comma-shaped character reads as the list separator in
                # listings yet compares as a different intent, so it splits
                # one intent into two groups the same way a semicolon
                # impostor does.
                raise ValueError(f"{label} must not contain comma impersonator characters")
            if _contains_pipe_impostor(value):
                # A pipe-shaped character reads as the shell pipe
                # separator in listings yet compares as a different
                # identity, so it impersonates the piped spelling the
                # same way a semicolon impostor does.
                raise ValueError(f"{label} must not contain pipe impersonator characters")
            if _contains_tilde_impostor(value):
                # A tilde-shaped character reads as the home directory
                # marker in listings yet compares as a different
                # identity, so it impersonates the tilded spelling the
                # same way a pipe impostor does.
                raise ValueError(f"{label} must not contain tilde impersonator characters")
            if _contains_caret_impostor(value):
                # A caret-shaped character reads as the pattern anchor
                # in listings yet compares as a different identity, so
                # it impersonates the anchored spelling the same way a
                # tilde impostor does.
                raise ValueError(f"{label} must not contain caret impersonator characters")
            if _contains_hash_impostor(value):
                # A hash-shaped character reads as the fragment marker
                # in listings yet compares as a different identity, so
                # it impersonates the hashed spelling the same way a
                # caret impostor does.
                raise ValueError(f"{label} must not contain hash impersonator characters")
            if _contains_ampersand_impostor(value):
                # An ampersand-shaped character reads as the query
                # separator in listings yet compares as a different
                # identity, so it impersonates the joined spelling the
                # same way a hash impostor does.
                raise ValueError(f"{label} must not contain ampersand impersonator characters")
            if _contains_question_impostor(value):
                # A question-shaped character reads as the query
                # marker in listings yet compares as a different
                # identity, so it impersonates the questioned spelling
                # the same way an ampersand impostor does.
                raise ValueError(f"{label} must not contain question impersonator characters")
            if _contains_exclamation_impostor(value):
                # An exclamation-shaped character reads as the history
                # expansion mark in listings yet compares as a
                # different identity, so it impersonates the exclaimed
                # spelling the same way a question impostor does.
                raise ValueError(f"{label} must not contain exclamation impersonator characters")
            if _contains_plus_impostor(value):
                # A plus-shaped character reads as the joining mark in
                # listings yet compares as a different identity, so it
                # impersonates the joined spelling the same way an
                # exclamation impostor does.
                raise ValueError(f"{label} must not contain plus impersonator characters")
            if _contains_cross_impostor(value):
                # A cross-shaped character reads as the letter x
                # joining mark in listings yet compares as a different
                # identity, so it impersonates the crossed spelling
                # the same way a plus impostor does.
                raise ValueError(f"{label} must not contain cross impersonator characters")
            if _contains_division_impostor(value):
                # A division-shaped character reads as the slash
                # separator in listings yet compares as a different
                # identity, so it impersonates the divided spelling
                # the same way a cross impostor does.
                raise ValueError(f"{label} must not contain division impersonator characters")
            if _contains_grave_impostor(value):
                # A grave-shaped character reads as the shell
                # substitution backtick in listings yet compares as a
                # different identity, so it impersonates the quoted
                # spelling the same way a division impostor does.
                raise ValueError(f"{label} must not contain grave impersonator characters")
            if _contains_dollar_impostor(value):
                # A dollar-shaped character reads as the currency marker in
                # listings yet compares as a different identity, so it
                # impersonates the dollar spelling the same way a grave
                # impostor does.
                raise ValueError(f"{label} must not contain dollar impersonator characters")
            if _contains_percent_impostor(value):
                # A percent-shaped character reads as the format marker in
                # listings yet compares as a different identity, so it
                # impersonates the percent spelling the same way a dollar
                # impostor does.
                raise ValueError(f"{label} must not contain percent impersonator characters")
            if _contains_equals_impostor(value):
                # An equals-shaped character reads as the assignment
                # separator in listings yet compares as a different
                # identity, so it impersonates the assigned spelling the
                # same way a percent impostor does.
                raise ValueError(f"{label} must not contain equals impersonator characters")
            if _contains_at_impostor(value):
                # An at-shaped character reads as the mention marker in
                # listings yet compares as a different identity, so it
                # impersonates the mentioned spelling the same way an equals
                # impostor does.
                raise ValueError(f"{label} must not contain at-sign impersonator characters")
            if _contains_backslash_impostor(value):
                # A backslash-shaped character reads as the path separator
                # in listings yet compares as a different identity, so it
                # impersonates the pathed spelling the same way an at-sign
                # impostor does.
                raise ValueError(f"{label} must not contain backslash impersonator characters")
            if any(char.isspace() and char != " " for char in value):
                # A non-plain-space whitespace character
                # renders as a plain space in listings yet
                # compares as a different intent, so it
                # splits one intent into two groups the
                # same way a slash impostor does. Plain
                # spaces stay valid: multi-word intents
                # use them.
                raise ValueError(f"{label} must not contain whitespace impersonator characters")
            if _contains_decomposed(value):
                # A decomposed spelling renders as the
                # composed spelling in listings yet
                # compares as a different intent, so it
                # splits one intent into two groups the
                # same way a whitespace impostor does.
                raise ValueError(f"{label} must not contain decomposed impersonator characters")
            stated.add(" ".join(unicodedata.normalize("NFC", value).split()).casefold())
            if chosen is None:
                chosen = value.strip()
    if len(stated) > 1:
        raise ValueError(f"{label} fields disagree")
    return chosen


def _finite_score(value: Any, field: str) -> None:
    # Scores decoded with parse_float=Decimal or built
    # as Fractions are stored numbers, as the experiment
    # gate accepts: rejecting them would fail a verified
    # report on a number the caller holds. Judge
    # finiteness and range on the stored value itself,
    # before converting: float() on a huge int or
    # Fraction raises OverflowError, leaking a crash
    # instead of the range verdict.
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        raise ValueError(f"{field} must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{field} must be a finite number")
    if not 0 <= value <= 1:
        raise ValueError(f"{field} must be between 0 and 1")


def _exact_score(value: Any, field: str) -> Fraction:
    # Decisions compare scores against thresholds and
    # tolerances, so they use the exact stored value,
    # as the experiment gate does: converting to float
    # first can move a score across a threshold it
    # exactly misses (a Fraction 1/3 and a Decimal
    # 0.33333333333333334 share one float, yet the
    # fraction is under the threshold).
    _finite_score(value, field)
    if isinstance(value, float):
        # A float score states a decimal accuracy (a
        # JSON number or a rounded report value), so
        # its exact value is the decimal it spells:
        # the binary expansion of 0.9 sits above 9/10
        # and would invent a drop against a candidate
        # at exactly 9/10 from its counts.
        return Fraction(Decimal(str(value)))
    if isinstance(value, Decimal) and value.as_tuple().exponent < -10_000:
        # Fraction(Decimal) materializes 10**exponent:
        # an exponent this far out names a value below
        # float resolution, so its float conversion
        # already decides it, as in the experiment gate.
        return Fraction(float(value))
    return Fraction(value)


def _fold_intent_name(name: str) -> str:
    # Intent names are matched across reports, so
    # letter case and whitespace runs must not split
    # one intent into two: "Chat", " chat " and
    # "web  search" fold the way dataset intents do.
    return " ".join(unicodedata.normalize("NFC", name).split()).casefold()


def _baseline_accuracies(baseline: Any) -> dict[str, Fraction]:
    if baseline is None:
        return {}
    if not isinstance(baseline, dict):
        raise ValueError("baseline must be an accuracy report or an intent accuracy mapping")
    if "per_intent" in baseline:
        per_intent = baseline["per_intent"]
        if not isinstance(per_intent, dict):
            raise ValueError("baseline per_intent must be an intent accuracy mapping")
        result: dict[str, Fraction] = {}
        seen_folded: set[str] = set()
        for intent, stats in per_intent.items():
            # Intent names are matched against candidate
            # support keys, so surrounding whitespace must
            # not hide a regression behind a mismatched
            # name; an empty or duplicated name after
            # normalising is malformed and fails loudly.
            # Names differing only by letter case or
            # whitespace runs name one intent twice, as
            # case-variant catalog ids do, so duplicates
            # are judged on the folded name. A non-text
            # name from a direct caller is malformed, not
            # an intent to coerce into text.
            if not isinstance(intent, str):
                raise ValueError("baseline intent names must be text")
            name = intent.strip()
            if not name:
                raise ValueError("baseline intent names must not be empty")
            if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in name):
                # An invisible character in a baseline
                # intent name never matches the
                # candidate's clean name, so its
                # regression hides behind a group
                # nobody can see in a listing.
                raise ValueError(
                    "baseline intent names must not contain invisible characters"
                )
            if any(_is_blank_rendering(char) for char in name):
                # A blank-rendering character shows as
                # nothing in listings yet never matches
                # the candidate's clean name, so its
                # regression hides behind a group the
                # same way.
                raise ValueError(
                    "baseline intent names must not contain blank-rendering characters"
                )
            if _contains_unassigned_or_private_use(name):
                # An unassigned or private-use character
                # shows as a box or blank in listings yet
                # compares as a different intent, as a
                # blank-rendering character does above.
                raise ValueError("baseline intent names must not contain unassigned or private-use characters")
            if _contains_orphan_mark(name):
                # An orphan combining mark renders on a
                # placeholder or vanishes in listings yet
                # compares as a different intent the
                # same way.
                raise ValueError("baseline intent names must not contain orphan combining marks")
            if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in name):
                # A Cyrillic lookalike letter reads as
                # the Latin letter or digit it resembles
                # in listings yet never matches the
                # candidate's clean name, so its
                # regression hides behind a group the
                # same way.
                raise ValueError(
                    "baseline intent names must not contain Cyrillic lookalike impersonator characters"
                )
            if any(char in _GREEK_LOOKALIKE_LETTERS for char in name):
                # A Greek lookalike letter reads as the
                # Latin letter it resembles in listings
                # yet never matches the candidate's clean
                # name, so its regression hides behind a
                # group the same way.
                raise ValueError(
                    "baseline intent names must not contain Greek lookalike impersonator characters"
                )
            if _contains_fullwidth(name):
                # A fullwidth letter or digit reads as
                # the ASCII letter or digit in listings
                # yet never matches the candidate's
                # clean name, so its regression hides
                # behind a group the same way.
                raise ValueError(
                    "baseline intent names must not contain fullwidth impersonator characters"
                )
            family = _compatibility_impostor_family(name)
            if family is not None:
                # A compatibility-folding form reads as
                # the plain spelling in listings yet
                # never matches the candidate's clean
                # name, so its regression hides behind
                # a group the same way.
                raise ValueError(
                    f"baseline intent names must not contain {family} impersonator characters"
                )
            family = _lookalike_letter_family(name)
            if family is not None:
                # A lookalike letter reads as the plain
                # Latin letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a compatibility-folding form does.
                raise ValueError(
                    f"baseline intent names must not contain {family} impersonator characters"
                )
            if _contains_dot_impostor(name):
                # A dot-shaped character reads as the dot
                # separator in listings yet never matches
                # the candidate's clean name, so its
                # regression hides behind a group the
                # same way a lookalike letter does.
                raise ValueError(
                    "baseline intent names must not contain dot impersonator characters"
                )
            if _contains_slash_impostor(name):
                # A slash-shaped character reads as the
                # slash separator in listings yet never
                # matches the candidate's clean name, so
                # its regression hides behind a group the
                # same way a dot impostor does.
                raise ValueError(
                    "baseline intent names must not contain slash impersonator characters"
                )
            if _contains_dash_impostor(name):
                # A dash-shaped character reads as the
                # hyphen separator in listings yet never
                # matches the candidate's clean name, so
                # its regression hides behind a group the
                # same way a slash impostor does.
                raise ValueError(
                    "baseline intent names must not contain dash impersonator characters"
                )
            if _contains_underscore_impostor(name):
                # A non-ASCII underscore reads as the
                # separator underscore in listings yet
                # compares as a different identity, so it
                # impersonates the underscored spelling
                # the same way a dash impostor does.
                raise ValueError(
                    "baseline intent names must not contain underscore impersonator characters"
                )
            if _contains_quote_impostor(name):
                # A typographic quote reads as the quote
                # character in listings yet compares as a
                # different identity, so it impersonates
                # the quoted spelling the same way an
                # underscore impostor does.
                raise ValueError(
                    "baseline intent names must not contain quote impersonator characters"
                )
            if _contains_asterisk_impostor(name):
                # An asterisk-shaped symbol reads as the glob
                # wildcard in listings yet compares as a
                # different identity, so it impersonates the
                # wildcard spelling the same way a quote
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain asterisk impersonator characters"
                )
            if _contains_parenthesis_impostor(name):
                # A parenthesis-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way an asterisk
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain parenthesis impersonator characters"
                )
            if _contains_bracket_impostor(name):
                # A bracket-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way a parenthesis
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain bracket impersonator characters"
                )
            if _contains_brace_impostor(name):
                # A brace-shaped ornament reads as the expansion
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # expanded spelling the same way a bracket
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain brace impersonator characters"
                )
            if _contains_angle_impostor(name):
                # An angle-shaped ornament reads as the redirection
                # bracket in listings yet compares as a
                # different identity, so it impersonates the
                # redirected spelling the same way a brace
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain angle impersonator characters"
                )
            if _contains_colon_impostor(name):
                # A colon-shaped character reads as the colon
                # separator in listings yet never matches the
                # candidate's clean name, so its regression hides
                # behind a group the same way an angle impostor
                # does.
                raise ValueError(
                    "baseline intent names must not contain colon impersonator characters"
                )
            if _contains_semicolon_impostor(name):
                # A semicolon-shaped character reads as the
                # parameter separator in listings yet never matches
                # the candidate's clean name, so its regression
                # hides behind a group the same way a colon
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain semicolon impersonator characters"
                )
            if _contains_comma_impostor(name):
                # A comma-shaped character reads as the list separator in
                # listings yet never matches the candidate's clean name, so
                # its regression hides behind a group the same way a
                # semicolon impostor does.
                raise ValueError(
                    "baseline intent names must not contain comma impersonator characters"
                )
            if _contains_pipe_impostor(name):
                # A pipe-shaped character reads as the shell pipe
                # separator in listings yet compares as a different
                # identity, so it impersonates the piped spelling the
                # same way a semicolon impostor does.
                raise ValueError(
                    "baseline intent names must not contain pipe impersonator characters"
                )
            if _contains_tilde_impostor(name):
                # A tilde-shaped character reads as the home directory
                # marker in listings yet compares as a different
                # identity, so it impersonates the tilded spelling the
                # same way a pipe impostor does.
                raise ValueError(
                    "baseline intent names must not contain tilde impersonator characters"
                )
            if _contains_caret_impostor(name):
                # A caret-shaped character reads as the pattern anchor
                # in listings yet compares as a different identity, so
                # it impersonates the anchored spelling the same way a
                # tilde impostor does.
                raise ValueError(
                    "baseline intent names must not contain caret impersonator characters"
                )
            if _contains_hash_impostor(name):
                # A hash-shaped character reads as the fragment marker
                # in listings yet compares as a different identity, so
                # it impersonates the hashed spelling the same way a
                # caret impostor does.
                raise ValueError(
                    "baseline intent names must not contain hash impersonator characters"
                )
            if _contains_ampersand_impostor(name):
                # An ampersand-shaped character reads as the query
                # separator in listings yet compares as a different
                # identity, so it impersonates the joined spelling the
                # same way a hash impostor does.
                raise ValueError(
                    "baseline intent names must not contain ampersand impersonator characters"
                )
            if _contains_question_impostor(name):
                # A question-shaped character reads as the query
                # marker in listings yet compares as a different
                # identity, so it impersonates the questioned spelling
                # the same way an ampersand impostor does.
                raise ValueError(
                    "baseline intent names must not contain question impersonator characters"
                )
            if _contains_exclamation_impostor(name):
                # An exclamation-shaped character reads as the history
                # expansion mark in listings yet compares as a
                # different identity, so it impersonates the exclaimed
                # spelling the same way a question impostor does.
                raise ValueError(
                    "baseline intent names must not contain exclamation impersonator characters"
                )
            if _contains_plus_impostor(name):
                # A plus-shaped character reads as the joining mark in
                # listings yet compares as a different identity, so it
                # impersonates the joined spelling the same way an
                # exclamation impostor does.
                raise ValueError(
                    "baseline intent names must not contain plus impersonator characters"
                )
            if _contains_cross_impostor(name):
                # A cross-shaped character reads as the letter x
                # joining mark in listings yet compares as a different
                # identity, so it impersonates the crossed spelling
                # the same way a plus impostor does.
                raise ValueError(
                    "baseline intent names must not contain cross impersonator characters"
                )
            if _contains_division_impostor(name):
                # A division-shaped character reads as the slash
                # separator in listings yet compares as a different
                # identity, so it impersonates the divided spelling
                # the same way a cross impostor does.
                raise ValueError(
                    "baseline intent names must not contain division impersonator characters"
                )
            if _contains_grave_impostor(name):
                # A grave-shaped character reads as the shell
                # substitution backtick in listings yet compares as a
                # different identity, so it impersonates the quoted
                # spelling the same way a division impostor does.
                raise ValueError(
                    "baseline intent names must not contain grave impersonator characters"
                )
            if _contains_dollar_impostor(name):
                # A dollar-shaped character reads as the currency marker in
                # listings yet compares as a different identity, so it
                # impersonates the dollar spelling the same way a grave
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain dollar impersonator characters"
                )
            if _contains_percent_impostor(name):
                # A percent-shaped character reads as the format marker in
                # listings yet compares as a different identity, so it
                # impersonates the percent spelling the same way a dollar
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain percent impersonator characters"
                )
            if _contains_equals_impostor(name):
                # An equals-shaped character reads as the assignment
                # separator in listings yet compares as a different
                # identity, so it impersonates the assigned spelling the
                # same way a percent impostor does.
                raise ValueError(
                    "baseline intent names must not contain equals impersonator characters"
                )
            if _contains_at_impostor(name):
                # An at-shaped character reads as the mention marker in
                # listings yet compares as a different identity, so it
                # impersonates the mentioned spelling the same way an equals
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain at-sign impersonator characters"
                )
            if _contains_backslash_impostor(name):
                # A backslash-shaped character reads as the path separator
                # in listings yet compares as a different identity, so it
                # impersonates the pathed spelling the same way an at-sign
                # impostor does.
                raise ValueError(
                    "baseline intent names must not contain backslash impersonator characters"
                )
            if any(char.isspace() and char != " " for char in name):
                # A non-plain-space whitespace character
                # renders as a plain space in listings yet
                # never matches the candidate's clean name,
                # so its regression hides behind a group
                # the same way a slash impostor does.
                # Plain spaces stay valid: multi-word
                # intents use them.
                raise ValueError(
                    "baseline intent names must not contain whitespace impersonator characters"
                )
            if _contains_decomposed(name):
                # A decomposed spelling renders as the
                # composed spelling in listings yet never
                # matches the candidate's clean name, so
                # its regression hides behind a group the
                # same way a whitespace impostor does.
                raise ValueError(
                    "baseline intent names must not contain decomposed impersonator characters"
                )
            if _fold_intent_name(name) in seen_folded:
                raise ValueError(f"baseline intent {name} is duplicated")
            seen_folded.add(_fold_intent_name(name))
            intent = name
            # A malformed baseline entry must fail loudly:
            # dropping the intent silently would hide its
            # regression and leave promotion unblocked.
            if isinstance(stats, dict):
                if "support" in stats or "correct" in stats:
                    # Counts reconcile only as a pair: an
                    # entry carrying one count beside an
                    # accuracy states a number nobody can
                    # verify, and skipping it while the
                    # accuracy decides would wave a
                    # malformed entry through the gate.
                    if "support" not in stats or "correct" not in stats:
                        raise ValueError(
                            f"baseline counts for {intent} must carry both support and correct"
                        )
                    # Recompute the raw accuracy from the
                    # counts: the stored accuracy field is
                    # rounded, and deciding a regression on
                    # the rounded value would hide a raw
                    # drop past the tolerance.
                    support = stats["support"]
                    correct = stats["correct"]
                    if isinstance(support, bool) or not isinstance(support, int) or support <= 0:
                        raise ValueError(f"baseline support for {intent} must be a positive integer")
                    if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= support:
                        raise ValueError(f"baseline correct for {intent} must be an integer within support")
                    raw_accuracy = Fraction(correct, support)
                    if "accuracy" in stats:
                        # A stored accuracy beside its own
                        # counts must agree with them
                        # (beyond four-decimal rounding):
                        # silently recomputing past a
                        # contradicting number would decide
                        # on a corrupt report, and a
                        # malformed accuracy must fail
                        # loudly instead of being skipped
                        # because the counts branch never
                        # looked at it.
                        stored_accuracy = _exact_score(
                            stats["accuracy"], f"baseline accuracy for {intent}"
                        )
                        if abs(stored_accuracy - raw_accuracy) > Fraction(1, 5000):
                            raise ValueError(
                                f"baseline accuracy for {intent} does not match its counts"
                            )
                    result[str(intent)] = raw_accuracy
                elif "accuracy" not in stats:
                    raise ValueError(f"baseline accuracy for {intent} is missing")
                else:
                    result[str(intent)] = _exact_score(stats["accuracy"], f"baseline accuracy for {intent}")
            else:
                result[str(intent)] = _exact_score(stats, f"baseline accuracy for {intent}")
        return result
    result = {}
    seen_folded = set()
    for intent, value in baseline.items():
        if not isinstance(intent, str):
            raise ValueError("baseline intent names must be text")
        name = intent.strip()
        if not name:
            raise ValueError("baseline intent names must not be empty")
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in name):
            raise ValueError(
                "baseline intent names must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in name):
            raise ValueError(
                "baseline intent names must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(name):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # compares as a different intent, as a
            # blank-rendering character does above.
            raise ValueError("baseline intent names must not contain unassigned or private-use characters")
        if _contains_orphan_mark(name):
            # An orphan combining mark renders on a
            # placeholder or vanishes in listings yet
            # compares as a different intent the
            # same way.
            raise ValueError("baseline intent names must not contain orphan combining marks")
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in name):
            raise ValueError(
                "baseline intent names must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in name):
            raise ValueError(
                "baseline intent names must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(name):
            raise ValueError(
                "baseline intent names must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(name)
        if family is not None:
            raise ValueError(
                f"baseline intent names must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(name)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"baseline intent names must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(name):
            # A dot-shaped character reads as the dot
            # separator in listings yet never matches
            # the candidate's clean name, so its
            # regression hides behind a group the
            # same way a lookalike letter does.
            raise ValueError(
                "baseline intent names must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(name):
            # A slash-shaped character reads as the
            # slash separator in listings yet never
            # matches the candidate's clean name, so
            # its regression hides behind a group the
            # same way a dot impostor does.
            raise ValueError(
                "baseline intent names must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(name):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet never
            # matches the candidate's clean name, so
            # its regression hides behind a group the
            # same way a slash impostor does.
            raise ValueError(
                "baseline intent names must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(name):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "baseline intent names must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(name):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "baseline intent names must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(name):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(name):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(name):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(name):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(name):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(name):
            # A colon-shaped character reads as the colon
            # separator in listings yet never matches the
            # candidate's clean name, so its regression hides
            # behind a group the same way an angle impostor
            # does.
            raise ValueError(
                "baseline intent names must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(name):
            # A semicolon-shaped character reads as the semicolon
            # separator in listings yet never matches the
            # candidate's clean name, so its regression hides
            # behind a group the same way an angle impostor
            # does.
            raise ValueError(
                "baseline intent names must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(name):
            # A comma-shaped character reads as the list separator in
            # listings yet never matches the candidate's clean name, so its
            # regression hides behind a group the same way a semicolon
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(name):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a semicolon impostor does.
            raise ValueError(
                "baseline intent names must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(name):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                "baseline intent names must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(name):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(name):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(name):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                "baseline intent names must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(name):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "baseline intent names must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(name):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "baseline intent names must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(name):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "baseline intent names must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(name):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                "baseline intent names must not contain cross impersonator characters"
            )
        if _contains_division_impostor(name):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain division impersonator characters"
            )
        if _contains_grave_impostor(name):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                "baseline intent names must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(name):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                "baseline intent names must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(name):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(name):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain equals impersonator characters"
            )
        if _contains_at_impostor(name):
            # An at-shaped character reads as the mention marker in listings
            # yet compares as a different identity, so it impersonates the
            # mentioned spelling the same way an equals impostor does.
            raise ValueError(
                "baseline intent names must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(name):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                "baseline intent names must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in name):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # never matches the candidate's clean name,
            # so its regression hides behind a group
            # the same way a slash impostor does.
            # Plain spaces stay valid: multi-word
            # intents use them.
            raise ValueError(
                "baseline intent names must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(name):
            # A decomposed spelling renders as the
            # composed spelling in listings yet never
            # matches the candidate's clean name, so
            # its regression hides behind a group the
            # same way a whitespace impostor does.
            raise ValueError(
                "baseline intent names must not contain decomposed impersonator characters"
            )
        if _fold_intent_name(name) in seen_folded:
            raise ValueError(f"baseline intent {name} is duplicated")
        seen_folded.add(_fold_intent_name(name))
        result[name] = _exact_score(value, f"baseline accuracy for {name}")
    return result


def accuracy_report(
    records: list[dict[str, Any]],
    baseline: dict[str, Any] | None = None,
    tolerance: float = 0.0,
    pass_threshold: float = 1.0,
) -> dict[str, Any]:
    """Measure per-intent accuracy, confusion pairs and regressions.

    Records may carry ``expected_intent``/``predicted_intent`` labels, a
    boolean ``correct`` flag, or a 0..1 ``score``. When only a score is
    present, a record passes at ``pass_threshold``. Accuracy drops beyond
    ``tolerance`` against ``baseline`` are reported as regressions and
    block promotion.
    """
    if not isinstance(records, (list, tuple)):
        # A bare value or mapping is not a list of
        # records: iterating it would crash on a
        # non-iterable or score its keys instead of
        # naming the caller error, as with a bare
        # mistakes list.
        raise ValueError("records must be a list of accuracy records")
    if not records:
        raise ValueError("At least one accuracy record is required")
    tolerance_exact = _exact_score(tolerance, "tolerance")
    threshold = _exact_score(pass_threshold, "pass_threshold")

    support: Counter[str] = Counter()
    correct_by_intent: Counter[str] = Counter()
    score_totals: defaultdict[str, Fraction] = defaultdict(Fraction)
    score_counts: Counter[str] = Counter()
    confusion: Counter[tuple[str, str]] = Counter()
    correct_total = 0
    # Intent names fold the way they match across
    # reports: "Chat", " chat " and "web  search" state
    # one intent, so records are grouped and scored on
    # the folded name and the first-seen spelling names
    # the intent in the report. Scoring on the exact
    # spelling would mark a case-variant prediction
    # wrong and split one intent into two per_intent
    # entries the promotion gate then rejects as
    # duplicated.
    expected_display: dict[str, str] = {}
    predicted_display: dict[str, str] = {}

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be an object")
        expected_name = _first_text(record, _EXPECTED_FIELDS, f"Record {index} expected intent") or "unknown"
        expected_fold = _fold_intent_name(expected_name)
        expected = expected_display.setdefault(expected_fold, expected_name)
        predicted_name = _first_text(record, _PREDICTED_FIELDS, f"Record {index} predicted intent")
        predicted = (
            predicted_display.setdefault(_fold_intent_name(predicted_name), predicted_name)
            if predicted_name is not None
            else None
        )
        labels_match = predicted is not None and _fold_intent_name(predicted) == expected_fold
        score = _exact_score(record["score"], f"Record {index} score") if "score" in record else None
        if predicted is not None and score is not None and (score >= threshold) != labels_match:
            # A stated prediction and a stated score are
            # two verdicts on the same record: a label
            # matching the expected intent beside a score
            # under the pass threshold (or a mismatching
            # label beside a passing score) states both,
            # and silently scoring on the label would
            # count the record against a verdict its
            # score denies, as the flag check below
            # already rejects beside a score.
            raise ValueError(
                f"Record {index} score contradicts its predicted label"
            )
        if "correct" in record:
            if not isinstance(record["correct"], bool):
                raise ValueError(f"Record {index} correct must be a boolean")
            correct = record["correct"]
            if predicted is not None and correct != labels_match:
                raise ValueError(
                    f"Record {index} correct flag contradicts its predicted label"
                )
            if predicted is None and score is not None and correct != (score >= threshold):
                # With no predicted label, the flag and the
                # score state the record's only verdicts: a
                # flag that disagrees with the score at the
                # pass threshold states two verdicts, and
                # silently keeping the flag would score the
                # record against a verdict its score denies.
                raise ValueError(
                    f"Record {index} correct flag contradicts its score"
                )
        elif predicted is not None:
            correct = labels_match
        elif score is not None:
            correct = score >= threshold
        else:
            raise ValueError(f"Record {index} needs predicted_intent, correct, or score")
        if predicted is None:
            # The synthetic failure label folds like a
            # stated prediction: a record with no label
            # and a record predicting "Incorrect" state
            # one predicted label, so both share the
            # first-seen spelling instead of splitting
            # one confusion pair by letter case.
            predicted = (
                expected
                if correct
                else predicted_display.setdefault("incorrect", "incorrect")
            )

        support[expected] += 1
        if correct:
            correct_total += 1
            correct_by_intent[expected] += 1
        else:
            # Every incorrect record carries a confusion
            # pair, so the pair counts reconcile with
            # total minus correct: a stated prediction
            # that folds to the expected intent cannot be
            # incorrect (the flag check above rejects the
            # contradiction), but the synthetic failure
            # label folds to "incorrect", so an intent
            # itself named "incorrect" would otherwise
            # lose its failures from the confusion
            # tracking entirely.
            confusion[(expected, predicted)] += 1
        if score is not None:
            score_totals[expected] += score
            score_counts[expected] += 1

    per_intent: dict[str, dict[str, Any]] = {}
    # Order intents on the folded name, as they are
    # grouped: the first-seen spelling is display
    # only, so ordering on it would let letter case
    # move an intent ("Bravo" before "alpha") and
    # the same folded data would report in a
    # different order when another spelling is
    # seen first.
    for intent in sorted(support, key=_fold_intent_name):
        stats: dict[str, Any] = {
            "support": support[intent],
            "correct": correct_by_intent[intent],
            "accuracy": round(correct_by_intent[intent] / support[intent], 4),
        }
        if score_counts[intent]:
            stats["average_score"] = round(float(score_totals[intent] / score_counts[intent]), 4)
        per_intent[intent] = stats

    # Rank weakest intents on the raw accuracy, not
    # the rounded report value: two intents can both
    # report 0.9 while their raw accuracies differ,
    # and the weaker one must still rank first.
    weakest_intents = [
        intent
        for intent, _ in sorted(
            per_intent.items(),
            key=lambda item: (
                Fraction(correct_by_intent[item[0]], support[item[0]]),
                -item[1]["support"],
                # Break ties on the folded name, as
                # intents are grouped: breaking them on
                # the first-seen spelling would rank
                # "Bravo" ahead of "alpha" on letter
                # case alone, and the same folded data
                # would rank differently when another
                # spelling is seen first.
                _fold_intent_name(item[0]),
            ),
        )
    ]
    confusion_pairs = [
        {"expected": expected, "predicted": predicted, "count": count}
        for (expected, predicted), count in sorted(
            confusion.items(),
            key=lambda item: (
                -item[1],
                _fold_intent_name(item[0][0]),
                _fold_intent_name(item[0][1]),
            ),
        )
    ]

    baseline_map = _baseline_accuracies(baseline)
    # Candidate intents are grouped on the folded
    # name above, so each folded name names exactly
    # one candidate intent.
    folded_support = {_fold_intent_name(name): name for name in support}
    regressions = []
    # Order regressions on the folded intent name, as
    # per_intent is ordered: the baseline spelling is
    # display only, so ordering on it would list
    # "Bravo" before "alpha" on letter case alone and
    # the same folded data would report its
    # regressions in a different order when another
    # spelling is stated first.
    for intent, baseline_accuracy in sorted(
        baseline_map.items(), key=lambda item: _fold_intent_name(item[0])
    ):
        # Match the baseline intent against the
        # candidate intents on the folded name: a
        # "Chat" baseline against "chat" records is
        # one intent, and comparing it against zero
        # support would invent a drop to 0.0.
        candidate_intent = folded_support.get(_fold_intent_name(intent))
        # Decide regressions on the raw accuracy, not
        # the rounded report value: a candidate at
        # 0.90004 reports 0.9, and comparing the rounded
        # value would overstate its drop against a
        # 0.9001 baseline beyond the tolerance.
        if candidate_intent is not None:
            candidate_accuracy = Fraction(
                correct_by_intent[candidate_intent], support[candidate_intent]
            )
        else:
            candidate_accuracy = Fraction(0)
        # Decide on the exact drop, report the rounded
        # one: rounding first would hide a drop of
        # 0.000149 behind 0.0001 and wave it through a
        # 0.0001 tolerance it actually exceeds, and
        # float subtraction can read an exact drop past
        # the tolerance as under it.
        raw_drop = baseline_accuracy - candidate_accuracy
        if raw_drop > tolerance_exact:
            regressions.append(
                {
                    "intent": candidate_intent or intent,
                    "baseline_accuracy": round(float(baseline_accuracy), 4),
                    "candidate_accuracy": round(float(candidate_accuracy), 4),
                    "drop": round(float(raw_drop), 4),
                }
            )

    accuracy = round(correct_total / len(records), 4)
    return {
        "total": len(records),
        "correct": correct_total,
        "accuracy": accuracy,
        "per_intent": per_intent,
        "weakest_intents": weakest_intents,
        "confusion_pairs": confusion_pairs,
        "regressions": regressions,
        "promotion_blocked": bool(regressions),
    }


def _validate_regression_entries(regressions: Any, prefix: str) -> None:
    # A regression entry blocks promotion and is quoted
    # in progress logs, so its intent and numbers must
    # be inspectable wherever the entry travels: an
    # entry naming no intent cannot be matched against
    # a recomputation, a folded duplicate lists one
    # intent twice, and numbers that contradict each
    # other state a regression no accuracy pair
    # produced.
    if not isinstance(regressions, list) or any(
        not isinstance(entry, dict) for entry in regressions
    ):
        raise ValueError(f"{prefix}s must be a list of objects")
    seen: set[str] = set()
    for entry in regressions:
        intent = entry.get("intent")
        if not isinstance(intent, str) or not intent.strip():
            raise ValueError(f"{prefix} entries must name an intent")
        # Intent names fold the way they match across
        # reports, so "Chat" beside " chat " lists one
        # intent twice instead of hiding a duplicate
        # behind a mismatched name.
        name = intent.strip()
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in name):
            # An invisible character makes one
            # regression entry list an intent no
            # recomputation can match, so the entry
            # blocks promotion under a name nobody
            # can see in the report.
            raise ValueError(f"{prefix} intent must not contain invisible characters")
        if any(_is_blank_rendering(char) for char in name):
            # A blank-rendering character shows as
            # nothing in listings yet names an intent
            # no recomputation can match, so the entry
            # blocks promotion under a name nobody can
            # see the same way.
            raise ValueError(f"{prefix} intent must not contain blank-rendering characters")
        if _contains_unassigned_or_private_use(name):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # compares as a different intent, as a
            # blank-rendering character does above.
            raise ValueError(f"{prefix} intent must not contain unassigned or private-use characters")
        if _contains_orphan_mark(name):
            # An orphan combining mark renders on a
            # placeholder or vanishes in listings yet
            # compares as a different intent the
            # same way.
            raise ValueError(f"{prefix} intent must not contain orphan combining marks")
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in name):
            # A Cyrillic lookalike letter reads as the
            # Latin letter or digit it resembles in
            # listings yet names an intent no
            # recomputation can match, so the entry
            # blocks promotion under a name nobody can
            # see the same way.
            raise ValueError(f"{prefix} intent must not contain Cyrillic lookalike impersonator characters")
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in name):
            # A Greek lookalike letter reads as the
            # Latin letter it resembles in listings
            # yet names an intent no recomputation can
            # match, so the entry blocks promotion
            # under a name nobody can see the same way.
            raise ValueError(f"{prefix} intent must not contain Greek lookalike impersonator characters")
        if _contains_fullwidth(name):
            # A fullwidth letter or digit reads as the
            # ASCII letter or digit in listings yet
            # names an intent no recomputation can
            # match, so the entry blocks promotion
            # under a name nobody can see the same
            # way.
            raise ValueError(f"{prefix} intent must not contain fullwidth impersonator characters")
        family = _compatibility_impostor_family(name)
        if family is not None:
            # A compatibility-folding form reads as
            # the plain spelling in listings yet names
            # an intent no recomputation can match, so
            # the entry blocks promotion under a name
            # nobody can see the same way.
            raise ValueError(f"{prefix} intent must not contain {family} impersonator characters")
        family = _lookalike_letter_family(name)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"{prefix} intent must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(name):
            # A dot-shaped character reads as the dot
            # separator in listings yet names an intent
            # no recomputation can match, so the entry
            # blocks promotion under a name nobody can
            # see the same way a lookalike letter does.
            raise ValueError(f"{prefix} intent must not contain dot impersonator characters")
        if _contains_slash_impostor(name):
            # A slash-shaped character reads as the
            # slash separator in listings yet names an
            # intent no recomputation can match, so the
            # entry blocks promotion under a name nobody
            # can see the same way a dot impostor does.
            raise ValueError(f"{prefix} intent must not contain slash impersonator characters")
        if _contains_dash_impostor(name):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet names an
            # intent no recomputation can match, so the
            # entry blocks promotion under a name nobody
            # can see the same way a slash impostor does.
            raise ValueError(f"{prefix} intent must not contain dash impersonator characters")
        if _contains_underscore_impostor(name):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(f"{prefix} intent must not contain underscore impersonator characters")
        if _contains_quote_impostor(name):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(f"{prefix} intent must not contain quote impersonator characters")
        if _contains_asterisk_impostor(name):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain asterisk impersonator characters")
        if _contains_parenthesis_impostor(name):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain parenthesis impersonator characters")
        if _contains_bracket_impostor(name):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain bracket impersonator characters")
        if _contains_brace_impostor(name):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain brace impersonator characters")
        if _contains_angle_impostor(name):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain angle impersonator characters")
        if _contains_colon_impostor(name):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a different
            # identity, so it impersonates the colon spelling
            # the same way an angle impostor does.
            raise ValueError(f"{prefix} intent must not contain colon impersonator characters")
        if _contains_semicolon_impostor(name):
            # A semicolon-shaped character reads as the semicolon
            # separator in listings yet compares as a different
            # identity, so it impersonates the semicolon spelling
            # the same way an angle impostor does.
            raise ValueError(f"{prefix} intent must not contain semicolon impersonator characters")
        if _contains_comma_impostor(name):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way a semicolon
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain comma impersonator characters")
        if _contains_pipe_impostor(name):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a semicolon impostor does.
            raise ValueError(f"{prefix} intent must not contain pipe impersonator characters")
        if _contains_tilde_impostor(name):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(f"{prefix} intent must not contain tilde impersonator characters")
        if _contains_caret_impostor(name):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain caret impersonator characters")
        if _contains_hash_impostor(name):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain hash impersonator characters")
        if _contains_ampersand_impostor(name):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(f"{prefix} intent must not contain ampersand impersonator characters")
        if _contains_question_impostor(name):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(f"{prefix} intent must not contain question impersonator characters")
        if _contains_exclamation_impostor(name):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(f"{prefix} intent must not contain exclamation impersonator characters")
        if _contains_plus_impostor(name):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(f"{prefix} intent must not contain plus impersonator characters")
        if _contains_cross_impostor(name):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(f"{prefix} intent must not contain cross impersonator characters")
        if _contains_division_impostor(name):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain division impersonator characters")
        if _contains_grave_impostor(name):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(f"{prefix} intent must not contain grave impersonator characters")
        if _contains_dollar_impostor(name):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(f"{prefix} intent must not contain dollar impersonator characters")
        if _contains_percent_impostor(name):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain percent impersonator characters")
        if _contains_equals_impostor(name):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain equals impersonator characters")
        if _contains_at_impostor(name):
            # An at-shaped character reads as the mention marker in listings
            # yet compares as a different identity, so it impersonates the
            # mentioned spelling the same way an equals impostor does.
            raise ValueError(f"{prefix} intent must not contain at-sign impersonator characters")
        if _contains_backslash_impostor(name):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain backslash impersonator characters")
        if any(char.isspace() and char != " " for char in name):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # names an intent no recomputation can
            # match, so the entry blocks promotion under
            # a name nobody can see the same way a slash
            # impostor does. Plain spaces stay valid:
            # multi-word intents use them.
            raise ValueError(f"{prefix} intent must not contain whitespace impersonator characters")
        if _contains_decomposed(name):
            # A decomposed spelling renders as the
            # composed spelling in listings yet names
            # an intent no recomputation can match, so
            # the entry blocks promotion under a name
            # nobody can see the same way a whitespace
            # impostor does.
            raise ValueError(f"{prefix} intent must not contain decomposed impersonator characters")
        if _fold_intent_name(name) in seen:
            raise ValueError(f"{prefix} intent {name} is duplicated")
        seen.add(_fold_intent_name(name))
        numbers: dict[str, Fraction] = {}
        for field in ("baseline_accuracy", "candidate_accuracy", "drop"):
            if field in entry:
                numbers[field] = _exact_score(entry[field], f"{prefix} {field}")
        if len(numbers) == 3:
            expected_drop = numbers["baseline_accuracy"] - numbers["candidate_accuracy"]
            if abs(numbers["drop"] - expected_drop) > Fraction(1, 5000):
                raise ValueError(f"{prefix} drop does not match its accuracies")
        if (
            "baseline_accuracy" in numbers
            and "candidate_accuracy" in numbers
            and numbers["candidate_accuracy"] - numbers["baseline_accuracy"]
            > Fraction(1, 5000)
        ):
            # Accuracies showing the candidate above the
            # baseline beyond four-decimal rounding state
            # an improvement, not a regression: blocking
            # promotion on them would reject on numbers
            # that deny the regression they claim. Equal
            # rounded accuracies can still hide a raw
            # drop within the rounding slack, so only an
            # improvement past it fails.
            raise ValueError(f"{prefix} accuracies do not regress")
        if "drop" in numbers and len(numbers) == 2:
            # A drop stated beside only one accuracy
            # implies the other: a drop larger than its
            # baseline (or carrying its candidate past 1)
            # beyond four-decimal rounding implies an
            # accuracy outside 0..1, so the entry blocks
            # promotion on numbers no accuracy can take,
            # as a drop that disagrees with both
            # accuracies does.
            if (
                "baseline_accuracy" in numbers
                and numbers["drop"] - numbers["baseline_accuracy"]
                > Fraction(1, 5000)
            ):
                raise ValueError(
                    f"{prefix} drop exceeds its baseline accuracy"
                )
            if (
                "candidate_accuracy" in numbers
                and numbers["candidate_accuracy"] + numbers["drop"] - 1
                > Fraction(1, 5000)
            ):
                raise ValueError(
                    f"{prefix} drop exceeds the accuracy range"
                )


def _validate_confusion_pairs(
    confusion_pairs: Any,
    per_intent_ranking: dict[str, tuple[str, Fraction, int | None]] | None,
    evaluated: int | None,
    correct: int | None,
) -> None:
    # The top confusions are quoted in progress logs,
    # so a pair's labels and count must be inspectable
    # wherever the pair travels: an invisible character
    # splits one label into two nobody can tell apart,
    # a folded duplicate lists one pair twice, and
    # counts that contradict the quoted totals state
    # confusions no run produced, as with quoted
    # regressions above.
    if not isinstance(confusion_pairs, list) or any(
        not isinstance(entry, dict) for entry in confusion_pairs
    ):
        raise ValueError("confusion_pairs must be a list of objects")
    seen: set[tuple[str, str]] = set()
    by_expected: dict[str, int] = {}
    total_count = 0
    ranked: list[tuple[int, str, str]] = []
    for entry in confusion_pairs:
        expected = entry.get("expected")
        predicted = entry.get("predicted")
        if (
            not isinstance(expected, str)
            or not expected.strip()
            or not isinstance(predicted, str)
            or not predicted.strip()
        ):
            raise ValueError(
                "confusion_pairs entries must name expected and predicted labels"
            )
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for label in (expected, predicted)
            for char in label
        ):
            # A label carrying an invisible character
            # names an intent no recomputation can
            # match, so the pair would travel into the
            # log as a confusion nobody can verify, as
            # with per_intent names.
            raise ValueError(
                "confusion_pairs labels must not contain invisible characters"
            )
        if any(
            _is_blank_rendering(char)
            for label in (expected, predicted)
            for char in label
        ):
            # A label carrying a blank-rendering
            # character shows as the clean spelling in
            # listings yet names an intent no
            # recomputation can match, so the pair would
            # travel into the log as a confusion nobody
            # can verify the same way.
            raise ValueError(
                "confusion_pairs labels must not contain blank-rendering characters"
            )
        if any(_contains_unassigned_or_private_use(label) for label in (expected, predicted)):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # compares as a different label, as a
            # blank-rendering character does above.
            raise ValueError("confusion_pairs labels must not contain unassigned or private-use characters")
        if any(_contains_orphan_mark(label) for label in (expected, predicted)):
            # An orphan combining mark renders on a
            # placeholder or vanishes in listings yet
            # compares as a different label the
            # same way.
            raise ValueError("confusion_pairs labels must not contain orphan combining marks")
        if any(
            char in _CYRILLIC_LOOKALIKE_LETTERS
            for label in (expected, predicted)
            for char in label
        ):
            # A label carrying a Cyrillic lookalike
            # letter reads as the Latin letter or digit
            # it resembles in listings yet names an
            # intent no recomputation can match, so the
            # pair would travel into the log as a
            # confusion nobody can verify the same way.
            raise ValueError(
                "confusion_pairs labels must not contain Cyrillic lookalike impersonator characters"
            )
        if any(
            char in _GREEK_LOOKALIKE_LETTERS
            for label in (expected, predicted)
            for char in label
        ):
            # A label carrying a Greek lookalike letter
            # reads as the Latin letter it resembles in
            # listings yet names an intent no
            # recomputation can match, so the pair would
            # travel into the log as a confusion nobody
            # can verify the same way.
            raise ValueError(
                "confusion_pairs labels must not contain Greek lookalike impersonator characters"
            )
        if any(_contains_fullwidth(label) for label in (expected, predicted)):
            # A label carrying a fullwidth letter or
            # digit reads as the ASCII spelling in
            # listings yet names an intent no
            # recomputation can match, so the pair
            # would travel into the log as a confusion
            # nobody can verify the same way.
            raise ValueError(
                "confusion_pairs labels must not contain fullwidth impersonator characters"
            )
        for label in (expected, predicted):
            family = _compatibility_impostor_family(label)
            if family is not None:
                # A label carrying a compatibility-
                # folding form reads as the plain
                # spelling in listings yet names an
                # intent no recomputation can match,
                # so the pair would travel into the log
                # as a confusion nobody can verify the
                # same way.
                raise ValueError(
                    f"confusion_pairs labels must not contain {family} impersonator characters"
                )
            family = _lookalike_letter_family(label)
            if family is not None:
                # A lookalike letter reads as the plain
                # Latin letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a compatibility-folding form does.
                raise ValueError(
                    f"confusion_pairs labels must not contain {family} impersonator characters"
                )
        if any(_contains_dot_impostor(label) for label in (expected, predicted)):
            # A label carrying a dot-shaped character
            # reads as the dotted spelling in listings
            # yet names an intent no recomputation can
            # match, so the pair would travel into the
            # log as a confusion nobody can verify the
            # same way a lookalike letter does.
            raise ValueError(
                "confusion_pairs labels must not contain dot impersonator characters"
            )
        if any(_contains_slash_impostor(label) for label in (expected, predicted)):
            # A label carrying a slash-shaped character
            # reads as the slashed spelling in listings
            # yet names an intent no recomputation can
            # match, so the pair would travel into the
            # log as a confusion nobody can verify the
            # same way a dot impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain slash impersonator characters"
            )
        if any(_contains_dash_impostor(label) for label in (expected, predicted)):
            # A label carrying a dash-shaped character
            # reads as the hyphenated spelling in listings
            # yet names an intent no recomputation can
            # match, so the pair would travel into the
            # log as a confusion nobody can verify the
            # same way a slash impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain dash impersonator characters"
            )
        if any(_contains_underscore_impostor(label) for label in (expected, predicted)):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain underscore impersonator characters"
            )
        if any(_contains_quote_impostor(label) for label in (expected, predicted)):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain quote impersonator characters"
            )
        if any(_contains_asterisk_impostor(label) for label in (expected, predicted)):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain asterisk impersonator characters"
            )
        if any(_contains_parenthesis_impostor(label) for label in (expected, predicted)):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain parenthesis impersonator characters"
            )
        if any(_contains_bracket_impostor(label) for label in (expected, predicted)):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain bracket impersonator characters"
            )
        if any(_contains_brace_impostor(label) for label in (expected, predicted)):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain brace impersonator characters"
            )
        if any(_contains_angle_impostor(label) for label in (expected, predicted)):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain angle impersonator characters"
            )
        if any(_contains_colon_impostor(label) for label in (expected, predicted)):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a different
            # identity, so it impersonates the colon spelling
            # the same way an angle impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain colon impersonator characters"
            )
        if any(_contains_semicolon_impostor(label) for label in (expected, predicted)):
            # A semicolon-shaped character reads as the semicolon
            # separator in listings yet compares as a different
            # identity, so it impersonates the semicolon spelling
            # the same way an angle impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain semicolon impersonator characters"
            )
        if any(_contains_comma_impostor(label) for label in (expected, predicted)):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way a semicolon
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain comma impersonator characters"
            )
        if any(_contains_pipe_impostor(label) for label in (expected, predicted)):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a semicolon impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain pipe impersonator characters"
            )
        if any(_contains_tilde_impostor(label) for label in (expected, predicted)):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain tilde impersonator characters"
            )
        if any(_contains_caret_impostor(label) for label in (expected, predicted)):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain caret impersonator characters"
            )
        if any(_contains_hash_impostor(label) for label in (expected, predicted)):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain hash impersonator characters"
            )
        if any(_contains_ampersand_impostor(label) for label in (expected, predicted)):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain ampersand impersonator characters"
            )
        if any(_contains_question_impostor(label) for label in (expected, predicted)):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain question impersonator characters"
            )
        if any(_contains_exclamation_impostor(label) for label in (expected, predicted)):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain exclamation impersonator characters"
            )
        if any(_contains_plus_impostor(label) for label in (expected, predicted)):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain plus impersonator characters"
            )
        if any(_contains_cross_impostor(label) for label in (expected, predicted)):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain cross impersonator characters"
            )
        if any(_contains_division_impostor(label) for label in (expected, predicted)):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain division impersonator characters"
            )
        if any(_contains_grave_impostor(label) for label in (expected, predicted)):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain grave impersonator characters"
            )
        if any(_contains_dollar_impostor(label) for label in (expected, predicted)):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                "confusion_pairs labels must not contain dollar impersonator characters"
            )
        if any(_contains_percent_impostor(label) for label in (expected, predicted)):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain percent impersonator characters"
            )
        if any(_contains_equals_impostor(label) for label in (expected, predicted)):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain equals impersonator characters"
            )
        if any(_contains_at_impostor(label) for label in (expected, predicted)):
            # An at-shaped character reads as the mention marker in listings
            # yet compares as a different identity, so it impersonates the
            # mentioned spelling the same way an equals impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain at-sign impersonator characters"
            )
        if any(_contains_backslash_impostor(label) for label in (expected, predicted)):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain backslash impersonator characters"
            )
        if any(
            char.isspace() and char != " "
            for label in (expected, predicted)
            for char in label
        ):
            # A label carrying a non-plain-space
            # whitespace character renders as the plain
            # spelling in listings yet names an intent
            # no recomputation can match, so the pair
            # would travel into the log as a confusion
            # nobody can verify the same way a slash
            # impostor does. Plain spaces stay valid:
            # multi-word labels use them.
            raise ValueError(
                "confusion_pairs labels must not contain whitespace impersonator characters"
            )
        if any(_contains_decomposed(label) for label in (expected, predicted)):
            # A label carrying a decomposed spelling
            # renders as the composed spelling in
            # listings yet names an intent no
            # recomputation can match, so the pair would
            # travel into the log as a confusion nobody
            # can verify the same way a whitespace
            # impostor does.
            raise ValueError(
                "confusion_pairs labels must not contain decomposed impersonator characters"
            )
        count = entry.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("confusion_pairs counts must be positive integers")
        # Labels fold the way intent names fold across
        # reports, so "Chat" beside " chat " states one
        # pair twice instead of hiding a duplicate
        # behind a mismatched spelling.
        folded_pair = (_fold_intent_name(expected), _fold_intent_name(predicted))
        if folded_pair in seen:
            raise ValueError("confusion_pairs must not repeat a pair")
        seen.add(folded_pair)
        if folded_pair[0] == folded_pair[1] and folded_pair[0] != "incorrect":
            # A stated prediction folding to the
            # expected intent is a correct record, and
            # correct records carry no pair: only the
            # synthetic failure label pairs an intent
            # with itself, when the intent itself is
            # named "incorrect".
            raise ValueError("confusion_pairs entries must pair different labels")
        by_expected[folded_pair[0]] = by_expected.get(folded_pair[0], 0) + count
        total_count += count
        ranked.append((-count, folded_pair[0], folded_pair[1]))
    if ranked != sorted(ranked):
        # The quoted top confusions slice the head of
        # the list, so the list must already rank by
        # count, then folded labels, as accuracy_report
        # ranks it: an unranked list would quote a
        # smaller confusion ahead of the largest one.
        raise ValueError("confusion_pairs does not match its ranking")
    if evaluated is not None and correct is not None and total_count != evaluated - correct:
        # Every incorrect record carries a confusion
        # pair, so the pair counts add up to the
        # incorrect records the quoted totals state:
        # a sum beside them states confusions no run
        # produced, as per_intent counts beside their
        # totals would.
        raise ValueError("confusion_pairs counts do not match its overall counts")
    if per_intent_ranking is not None:
        for folded_expected in by_expected:
            if folded_expected not in per_intent_ranking:
                # A pair's expected label is an intent
                # the run measured, so it names one of
                # the breakdown's intents: a pair for an
                # intent the breakdown never measured
                # states a confusion its own breakdown
                # denies.
                raise ValueError(
                    "confusion_pairs expected labels do not match its per_intent intents"
                )
        for folded_name, (_, raw_accuracy, support) in per_intent_ranking.items():
            if support is not None and by_expected.get(folded_name, 0) != support - raw_accuracy * support:
                # A counted intent's pairs add up to its
                # incorrect records, as the pair counts
                # add up to the overall incorrect total:
                # a per-intent sum beside its counts
                # states confusions the breakdown denies.
                raise ValueError(
                    "confusion_pairs counts do not match its per_intent counts"
                )


def promotion_gate(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    tests_passed: bool,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Accept a candidate only when tests pass and accuracy holds or improves."""
    if not isinstance(baseline_report, dict):
        raise ValueError("baseline report must be an object")
    if not isinstance(candidate_report, dict):
        raise ValueError("candidate report must be an object")
    if not isinstance(tests_passed, bool):
        raise ValueError("tests_passed must be a boolean")
    tolerance_exact = _exact_score(tolerance, "tolerance")

    def _overall_accuracy(report: dict[str, Any], label: str) -> Fraction:
        # Recompute the raw overall accuracy from the
        # counts when the report carries them: the
        # stored accuracy field is rounded, and two
        # reports can both read 0.9522 while their raw
        # accuracies differ by a real drop.
        if "correct" in report or "total" in report:
            total = report.get("total")
            correct = report.get("correct")
            if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
                raise ValueError(f"{label} total must be a positive integer")
            if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= total:
                raise ValueError(f"{label} correct must be an integer within total")
            raw_accuracy = Fraction(correct, total)
            if "accuracy" in report:
                # A stored accuracy beside its own
                # counts must agree with them (beyond
                # four-decimal rounding), as supplied
                # regression numbers must agree with
                # each other: deciding on the counts
                # while ignoring a contradicting or
                # malformed accuracy would wave a
                # corrupt report through the gate.
                stored_accuracy = _exact_score(report["accuracy"], f"{label} accuracy")
                if abs(stored_accuracy - raw_accuracy) > Fraction(1, 5000):
                    raise ValueError(f"{label} accuracy does not match its counts")
            return raw_accuracy
        return _exact_score(report.get("accuracy"), f"{label} accuracy")

    baseline_accuracy = _overall_accuracy(baseline_report, "baseline")
    candidate_accuracy = _overall_accuracy(candidate_report, "candidate")

    def _check_per_intent_counts(report: dict[str, Any], label: str) -> None:
        # The gate decides overall accuracy from the
        # report counts and per-intent regressions from
        # the per_intent counts, so the two must describe
        # the same records: a report claiming 100 correct
        # of 100 overall while its per_intent counts cover
        # only 20 records would wave a candidate through
        # on counts nobody reconciled. When every intent
        # carries counts the sums must equal the overall
        # counts; when only some do, the counted sums must
        # still fit inside them.
        per_intent = report.get("per_intent")
        if not isinstance(per_intent, dict) or not per_intent:
            return
        # Validate the per-intent entries first so the
        # sums below only ever add checked counts.
        _baseline_accuracies(report)
        support_sum = 0
        correct_sum = 0
        counted = 0
        for stats in per_intent.values():
            if isinstance(stats, dict) and "support" in stats and "correct" in stats:
                counted += 1
                support_sum += stats["support"]
                correct_sum += stats["correct"]
        if "total" in report or "correct" in report:
            if counted == len(per_intent):
                if support_sum != report["total"] or correct_sum != report["correct"]:
                    raise ValueError(
                        f"{label} per_intent counts do not match its overall counts"
                    )
            elif (
                support_sum > report["total"]
                or correct_sum > report["correct"]
                # The uncounted records can add at most
                # one correct each, so counted counts that
                # leave the overall correct unreachable
                # describe different records too.
                or correct_sum + (report["total"] - support_sum) < report["correct"]
            ):
                raise ValueError(
                    f"{label} per_intent counts do not match its overall counts"
                )
        elif counted == len(per_intent):
            # With no overall counts the gate decides on
            # the stored accuracy, so counts covering
            # every intent must still reconcile with it
            # (beyond four-decimal rounding): a report
            # claiming 1.0 while its own counts say 5 of
            # 10 would be accepted on a number its counts
            # contradict.
            stored_accuracy = _exact_score(report.get("accuracy"), f"{label} accuracy")
            if abs(stored_accuracy - Fraction(correct_sum, support_sum)) > Fraction(1, 5000):
                raise ValueError(
                    f"{label} per_intent counts do not match its accuracy"
                )

    _check_per_intent_counts(baseline_report, "baseline")
    _check_per_intent_counts(candidate_report, "candidate")
    regressions = candidate_report.get("regressions")
    if regressions is not None:
        # A malformed regressions field must fail
        # loudly: treating a truthy non-list as a
        # regression list would block promotion on a
        # value nobody can inspect, and treating a
        # falsy one as no regressions would wave a
        # broken report through. Supplied entries are
        # validated the same way wherever they travel,
        # as in the compact summary.
        _validate_regression_entries(regressions, "candidate regression")
    candidate_blocked = candidate_report.get("promotion_blocked")
    if "promotion_blocked" in candidate_report:
        # promotion_blocked states whether the
        # candidate's own regressions block its
        # promotion, so the verdict must agree with
        # the regression list the candidate carries:
        # accepting a candidate whose report states
        # promotion is blocked beside an empty
        # regression list would grant a promotion
        # the candidate's own report refuses, as
        # the compact summary already rejects the
        # same mismatch in a quoted report. A
        # non-boolean verdict states no verdict at
        # all.
        if not isinstance(candidate_blocked, bool):
            raise ValueError("candidate promotion_blocked must be a boolean")
        if regressions is not None and candidate_blocked != bool(regressions):
            raise ValueError(
                "candidate promotion_blocked does not match its regressions"
            )
    # Always recompute per-intent regressions from
    # the reports themselves when both carry
    # per_intent data: a supplied empty regressions
    # list must not wave a real per-intent drop
    # through the gate. Supplied entries for intents
    # the recomputation does not cover are kept.
    def _per_intent_map(report: dict[str, Any]) -> dict[str, Fraction]:
        if isinstance(report, dict) and "per_intent" in report:
            return _baseline_accuracies(report)
        return {}

    computed: list[dict[str, Any]] = []
    candidate_map = _per_intent_map(candidate_report)
    # Per-intent names match across the two reports
    # on the folded name, as in accuracy_report: a
    # "Chat" baseline intent against a "chat"
    # candidate intent is one intent, not a drop to
    # zero. Folded candidate names are unique
    # because duplicated folded names were rejected
    # while reading each report.
    folded_candidate = {_fold_intent_name(name): name for name in candidate_map}
    # Order computed regressions on the folded intent
    # name, as accuracy_report orders its regressions:
    # the baseline spelling is display only, so
    # ordering on it would let letter case move a
    # regression in the gate report.
    for intent, baseline_value in sorted(
        _per_intent_map(baseline_report).items(),
        key=lambda item: _fold_intent_name(item[0]),
    ):
        candidate_name = intent if intent in candidate_map else folded_candidate.get(_fold_intent_name(intent))
        candidate_value = candidate_map[candidate_name] if candidate_name is not None else Fraction(0)
        # Decide on the exact drop, report the rounded
        # one, as in accuracy_report: rounding first
        # would hide a drop past the tolerance, and
        # float subtraction can read an exact drop past
        # the tolerance as under it.
        raw_drop = baseline_value - candidate_value
        if raw_drop > tolerance_exact:
            computed.append(
                {
                    "intent": candidate_name or intent,
                    "baseline_accuracy": round(float(baseline_value), 4),
                    "candidate_accuracy": round(float(candidate_value), 4),
                    "drop": round(float(raw_drop), 4),
                }
            )
    if regressions is None:
        regressions = computed
    else:
        covered = {_fold_intent_name(entry["intent"]) for entry in computed}
        regressions = computed + [
            entry
            for entry in regressions
            if _fold_intent_name(str(entry.get("intent", ""))) not in covered
        ]
    if candidate_blocked and not regressions:
        # A blocked verdict stated without a
        # regression list still needs its evidence:
        # when the recomputation finds no regression
        # either, the candidate claims a block no
        # regression supports, and accepting it
        # would overrule the candidate's own verdict
        # on evidence nobody stated.
        raise ValueError(
            "candidate promotion_blocked does not match its regressions"
        )
    # Decide on the exact delta, report the rounded
    # one: a raw drop of 0.000149 rounds to 0.0001 and
    # would pass a 0.0001 tolerance it actually
    # exceeds, and float subtraction can read an exact
    # drop past the tolerance as under it.
    raw_delta = candidate_accuracy - baseline_accuracy
    delta = round(float(raw_delta), 4)
    accepted = tests_passed and raw_delta >= -tolerance_exact and not regressions
    if not tests_passed:
        reason = "Rejected: regression tests did not pass."
    elif regressions:
        reason = "Rejected: per-intent accuracy regressed."
    elif raw_delta < -tolerance_exact:
        reason = "Rejected: overall accuracy dropped."
    elif raw_delta > 0:
        reason = "Accepted: tests passed and accuracy improved."
    else:
        reason = "Accepted: tests passed and accuracy held."
    return {
        "accepted": accepted,
        "baseline_accuracy": round(float(baseline_accuracy), 4),
        "candidate_accuracy": round(float(candidate_accuracy), 4),
        "delta": delta,
        "tests_passed": tests_passed,
        "regressions": regressions,
        "reason": reason,
    }


def compact_report(report: dict[str, Any]) -> dict[str, Any]:
    """Return a short structured progress summary for token-efficient logs."""
    if not isinstance(report, dict):
        # A list or bare value is not a report mapping:
        # reading keys off it would crash instead of
        # naming the caller error.
        raise ValueError("report must be an object")
    # A compact summary is what progress logs quote, so
    # a malformed score or count must fail here instead
    # of travelling into the log as a plausible number:
    # scores are finite and in range, counts are whole
    # numbers, correct fits inside total, and a stated
    # accuracy agrees with its own counts, as the
    # promotion gate already requires of full reports.
    for score_key in ("accuracy", "average_score"):
        if score_key in report:
            _finite_score(report[score_key], score_key)
    for count_key in ("case_count", "total", "correct"):
        if count_key in report:
            value = report[count_key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{count_key} must be a non-negative integer")
            try:
                str(value)
            except ValueError as exc:
                # A count past the int-to-string digit
                # limit is quoted verbatim in the compact
                # summary, so no log or report write can
                # encode it: name the oversized count
                # here, as the splits name an oversized
                # seed, instead of handing back a summary
                # that only fails when written.
                raise ValueError(f"{count_key} is too large") from exc
    if "total" in report and "correct" in report and report["correct"] > report["total"]:
        raise ValueError("correct must not exceed total")
    if (
        "case_count" in report
        and "correct" in report
        and report["correct"] > report["case_count"]
    ):
        # case_count counts the cases a run evaluated,
        # so a correct count beyond it states counts no
        # run produced even when no total is stated
        # beside them.
        raise ValueError("correct must not exceed case_count")
    if (
        "case_count" in report
        and "total" in report
        and report["case_count"] != report["total"]
    ):
        # case_count and total count the same evaluated
        # cases: a report stating both with different
        # values quotes two sizes for one run, and the
        # log would carry whichever a reader picks.
        raise ValueError("case_count does not match total")
    # The accuracy reconciles against the evaluated
    # count the report states: total when present,
    # otherwise case_count, which counts the same
    # evaluated cases (the two must already agree
    # when both are stated).
    evaluated = report.get("total", report.get("case_count"))
    if "accuracy" in report and evaluated is not None and evaluated == 0:
        # An accuracy over zero evaluated cases states
        # a number no run measured: quoting it beside
        # a zero total would carry a plausible-looking
        # score into the log, as the promotion gate
        # rejects a zero total beside its counts.
        raise ValueError("accuracy does not match its counts")
    if (
        "accuracy" in report
        and evaluated is not None
        and "correct" in report
        and evaluated > 0
        # Decide on the exact stored accuracy, as the
        # promotion gate does: float subtraction reads
        # an accuracy exactly 0.0002 from its counts
        # (0.2498 against 1 of 4) as just over the
        # tolerance and rejects a report the gate
        # accepts.
        and abs(
            _exact_score(report["accuracy"], "accuracy")
            - Fraction(report["correct"], evaluated)
        )
        > Fraction(1, 5000)
    ):
        raise ValueError("accuracy does not match its counts")
    # The per_intent breakdown is the source the quoted
    # weakest ranking ranks, so a breakdown whose counts
    # contradict the quoted totals, or whose stored
    # accuracies contradict its own counts, must fail
    # here instead of letting the log quote a ranking
    # over records the totals deny, as the promotion
    # gate already requires of full reports.
    per_intent_ranking: dict[str, tuple[str, Fraction, int | None]] | None = None
    if "per_intent" in report:
        per_intent = report["per_intent"]
        if not isinstance(per_intent, dict):
            raise ValueError("per_intent must be an intent accuracy mapping")
        per_intent_ranking = {}
        support_sum = 0
        correct_sum = 0
        counted_intents = 0
        for intent, stats in per_intent.items():
            if not isinstance(intent, str) or not intent.strip():
                raise ValueError("per_intent intent names must be non-empty strings")
            name = intent.strip()
            if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in name):
                # An invisible character in a quoted
                # intent name never matches the name a
                # recomputation produces, so the log
                # would rank an intent nobody can see,
                # as with baseline intent names.
                raise ValueError(
                    "per_intent intent names must not contain invisible characters"
                )
            if any(_is_blank_rendering(char) for char in name):
                # A blank-rendering character shows as
                # nothing in listings yet never matches
                # the name a recomputation produces, so
                # the log would rank an intent nobody
                # can see the same way.
                raise ValueError(
                    "per_intent intent names must not contain blank-rendering characters"
                )
            if _contains_unassigned_or_private_use(name):
                # An unassigned or private-use character
                # shows as a box or blank in listings yet
                # compares as a different intent, as a
                # blank-rendering character does above.
                raise ValueError("per_intent intent names must not contain unassigned or private-use characters")
            if _contains_orphan_mark(name):
                # An orphan combining mark renders on a
                # placeholder or vanishes in listings yet
                # compares as a different intent the
                # same way.
                raise ValueError("per_intent intent names must not contain orphan combining marks")
            if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in name):
                # A Cyrillic lookalike letter reads as
                # the Latin letter or digit it resembles
                # in listings yet never matches the name
                # a recomputation produces, so the log
                # would rank an intent nobody can see
                # the same way.
                raise ValueError(
                    "per_intent intent names must not contain Cyrillic lookalike impersonator characters"
                )
            if any(char in _GREEK_LOOKALIKE_LETTERS for char in name):
                # A Greek lookalike letter reads as the
                # Latin letter it resembles in listings
                # yet never matches the name a
                # recomputation produces, so the log
                # would rank an intent nobody can see
                # the same way.
                raise ValueError(
                    "per_intent intent names must not contain Greek lookalike impersonator characters"
                )
            if _contains_fullwidth(name):
                # A fullwidth letter or digit reads as
                # the ASCII letter or digit in listings
                # yet never matches the name a
                # recomputation produces, so the log
                # would rank an intent nobody can see
                # the same way.
                raise ValueError(
                    "per_intent intent names must not contain fullwidth impersonator characters"
                )
            family = _compatibility_impostor_family(name)
            if family is not None:
                # A compatibility-folding form reads as
                # the plain spelling in listings yet
                # never matches the name a recomputation
                # produces, so the log would rank an
                # intent nobody can see the same way.
                raise ValueError(
                    f"per_intent intent names must not contain {family} impersonator characters"
                )
            family = _lookalike_letter_family(name)
            if family is not None:
                # A lookalike letter reads as the plain
                # Latin letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a compatibility-folding form does.
                raise ValueError(
                    f"per_intent intent names must not contain {family} impersonator characters"
                )
            if _contains_dot_impostor(name):
                # A dot-shaped character reads as the dot
                # separator in listings yet never matches
                # the name a recomputation produces, so
                # the log would rank an intent nobody can
                # see the same way a lookalike letter
                # does.
                raise ValueError(
                    "per_intent intent names must not contain dot impersonator characters"
                )
            if _contains_slash_impostor(name):
                # A slash-shaped character reads as the
                # slash separator in listings yet never
                # matches the name a recomputation
                # produces, so the log would rank an
                # intent nobody can see the same way a
                # dot impostor does.
                raise ValueError(
                    "per_intent intent names must not contain slash impersonator characters"
                )
            if _contains_dash_impostor(name):
                # A dash-shaped character reads as the
                # hyphen separator in listings yet never
                # matches the name a recomputation
                # produces, so the log would rank an
                # intent nobody can see the same way a
                # lookalike letter does. A plain
                # hyphen-minus stays valid: hyphenated
                # intent names use it.
                raise ValueError(
                    "per_intent intent names must not contain dash impersonator characters"
                )
            if _contains_underscore_impostor(name):
                # A non-ASCII underscore reads as the
                # separator underscore in listings yet
                # compares as a different identity, so it
                # impersonates the underscored spelling
                # the same way a dash impostor does.
                raise ValueError(
                    "per_intent intent names must not contain underscore impersonator characters"
                )
            if _contains_quote_impostor(name):
                # A typographic quote reads as the quote
                # character in listings yet compares as a
                # different identity, so it impersonates
                # the quoted spelling the same way an
                # underscore impostor does.
                raise ValueError(
                    "per_intent intent names must not contain quote impersonator characters"
                )
            if _contains_asterisk_impostor(name):
                # An asterisk-shaped symbol reads as the glob
                # wildcard in listings yet compares as a
                # different identity, so it impersonates the
                # wildcard spelling the same way a quote
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain asterisk impersonator characters"
                )
            if _contains_parenthesis_impostor(name):
                # A parenthesis-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way an asterisk
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain parenthesis impersonator characters"
                )
            if _contains_bracket_impostor(name):
                # A bracket-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way a parenthesis
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain bracket impersonator characters"
                )
            if _contains_brace_impostor(name):
                # A brace-shaped ornament reads as the expansion
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # expanded spelling the same way a bracket
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain brace impersonator characters"
                )
            if _contains_angle_impostor(name):
                # An angle-shaped ornament reads as the redirection
                # bracket in listings yet compares as a
                # different identity, so it impersonates the
                # redirected spelling the same way a brace
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain angle impersonator characters"
                )
            if _contains_colon_impostor(name):
                # A colon-shaped character reads as the colon
                # separator in listings yet compares as a different
                # identity, so it impersonates the colon spelling
                # the same way an angle impostor does.
                raise ValueError(
                    "per_intent intent names must not contain colon impersonator characters"
                )
            if _contains_semicolon_impostor(name):
                # A semicolon-shaped character reads as the semicolon
                # separator in listings yet compares as a different
                # identity, so it impersonates the semicolon spelling
                # the same way an angle impostor does.
                raise ValueError(
                    "per_intent intent names must not contain semicolon impersonator characters"
                )
            if _contains_comma_impostor(name):
                # A comma-shaped character reads as the list separator in
                # listings yet compares as a different identity, so it
                # impersonates the comma spelling the same way a semicolon
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain comma impersonator characters"
                )
            if _contains_pipe_impostor(name):
                # A pipe-shaped character reads as the shell pipe
                # separator in listings yet compares as a different
                # identity, so it impersonates the piped spelling the
                # same way a semicolon impostor does.
                raise ValueError(
                    "per_intent intent names must not contain pipe impersonator characters"
                )
            if _contains_tilde_impostor(name):
                # A tilde-shaped character reads as the home directory
                # marker in listings yet compares as a different
                # identity, so it impersonates the tilded spelling the
                # same way a pipe impostor does.
                raise ValueError(
                    "per_intent intent names must not contain tilde impersonator characters"
                )
            if _contains_caret_impostor(name):
                # A caret-shaped character reads as the pattern anchor
                # in listings yet compares as a different identity, so
                # it impersonates the anchored spelling the same way a
                # tilde impostor does.
                raise ValueError(
                    "per_intent intent names must not contain caret impersonator characters"
                )
            if _contains_hash_impostor(name):
                # A hash-shaped character reads as the fragment marker
                # in listings yet compares as a different identity, so
                # it impersonates the hashed spelling the same way a
                # caret impostor does.
                raise ValueError(
                    "per_intent intent names must not contain hash impersonator characters"
                )
            if _contains_ampersand_impostor(name):
                # An ampersand-shaped character reads as the query
                # separator in listings yet compares as a different
                # identity, so it impersonates the joined spelling the
                # same way a hash impostor does.
                raise ValueError(
                    "per_intent intent names must not contain ampersand impersonator characters"
                )
            if _contains_question_impostor(name):
                # A question-shaped character reads as the query
                # marker in listings yet compares as a different
                # identity, so it impersonates the questioned spelling
                # the same way an ampersand impostor does.
                raise ValueError(
                    "per_intent intent names must not contain question impersonator characters"
                )
            if _contains_exclamation_impostor(name):
                # An exclamation-shaped character reads as the history
                # expansion mark in listings yet compares as a
                # different identity, so it impersonates the exclaimed
                # spelling the same way a question impostor does.
                raise ValueError(
                    "per_intent intent names must not contain exclamation impersonator characters"
                )
            if _contains_plus_impostor(name):
                # A plus-shaped character reads as the joining mark in
                # listings yet compares as a different identity, so it
                # impersonates the joined spelling the same way an
                # exclamation impostor does.
                raise ValueError(
                    "per_intent intent names must not contain plus impersonator characters"
                )
            if _contains_cross_impostor(name):
                # A cross-shaped character reads as the letter x
                # joining mark in listings yet compares as a different
                # identity, so it impersonates the crossed spelling
                # the same way a plus impostor does.
                raise ValueError(
                    "per_intent intent names must not contain cross impersonator characters"
                )
            if _contains_division_impostor(name):
                # A division-shaped character reads as the slash
                # separator in listings yet compares as a different
                # identity, so it impersonates the divided spelling
                # the same way a cross impostor does.
                raise ValueError(
                    "per_intent intent names must not contain division impersonator characters"
                )
            if _contains_grave_impostor(name):
                # A grave-shaped character reads as the shell
                # substitution backtick in listings yet compares as a
                # different identity, so it impersonates the quoted
                # spelling the same way a division impostor does.
                raise ValueError(
                    "per_intent intent names must not contain grave impersonator characters"
                )
            if _contains_dollar_impostor(name):
                # A dollar-shaped character reads as the currency marker in
                # listings yet compares as a different identity, so it
                # impersonates the dollar spelling the same way a grave
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain dollar impersonator characters"
                )
            if _contains_percent_impostor(name):
                # A percent-shaped character reads as the format marker in
                # listings yet compares as a different identity, so it
                # impersonates the percent spelling the same way a dollar
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain percent impersonator characters"
                )
            if _contains_equals_impostor(name):
                # An equals-shaped character reads as the assignment
                # separator in listings yet compares as a different
                # identity, so it impersonates the assigned spelling the
                # same way a percent impostor does.
                raise ValueError(
                    "per_intent intent names must not contain equals impersonator characters"
                )
            if _contains_at_impostor(name):
                # An at-shaped character reads as the mention marker in
                # listings yet compares as a different identity, so it
                # impersonates the mentioned spelling the same way an equals
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain at-sign impersonator characters"
                )
            if _contains_backslash_impostor(name):
                # A backslash-shaped character reads as the path separator
                # in listings yet compares as a different identity, so it
                # impersonates the pathed spelling the same way an at-sign
                # impostor does.
                raise ValueError(
                    "per_intent intent names must not contain backslash impersonator characters"
                )
            if any(char.isspace() and char != " " for char in name):
                # A non-plain-space whitespace character
                # renders as a plain space in listings yet
                # compares as a different identity, so it
                # impersonates the spaced spelling the same
                # way a backslash impostor does. Plain
                # spaces stay valid: multi-word names use
                # them, as the accuracy labels already
                # reject the same characters.
                raise ValueError(
                    "per_intent intent names must not contain whitespace impersonator characters"
                )
            if _contains_decomposed(name):
                # A decomposed spelling renders as the
                # composed spelling in listings yet
                # compares as a different identity, so it
                # impersonates the composed spelling the
                # same way a whitespace impostor does, as
                # the accuracy labels already reject it.
                raise ValueError(
                    "per_intent intent names must not contain decomposed impersonator characters"
                )
            folded_name = _fold_intent_name(name)
            if folded_name in per_intent_ranking:
                raise ValueError(f"per_intent intent {name} is duplicated")
            support: int | None = None
            if isinstance(stats, dict):
                if "support" in stats or "correct" in stats:
                    if "support" not in stats or "correct" not in stats:
                        raise ValueError(
                            f"per_intent counts for {name} must carry both support and correct"
                        )
                    support = stats["support"]
                    correct = stats["correct"]
                    if isinstance(support, bool) or not isinstance(support, int) or support <= 0:
                        raise ValueError(f"per_intent support for {name} must be a positive integer")
                    if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= support:
                        raise ValueError(f"per_intent correct for {name} must be an integer within support")
                    raw_accuracy = Fraction(correct, support)
                    if "accuracy" in stats:
                        stored_accuracy = _exact_score(stats["accuracy"], f"per_intent accuracy for {name}")
                        if abs(stored_accuracy - raw_accuracy) > Fraction(1, 5000):
                            raise ValueError(f"per_intent accuracy for {name} does not match its counts")
                    support_sum += support
                    correct_sum += correct
                    counted_intents += 1
                elif "accuracy" in stats:
                    raw_accuracy = _exact_score(stats["accuracy"], f"per_intent accuracy for {name}")
                else:
                    raise ValueError(f"per_intent accuracy for {name} is missing")
            else:
                raw_accuracy = _exact_score(stats, f"per_intent accuracy for {name}")
            per_intent_ranking[folded_name] = (name, raw_accuracy, support)
        if counted_intents:
            # Counted intents describe a subset of the
            # evaluated records, so their sums fit inside
            # the quoted totals even when only some
            # intents carry counts or only one total is
            # stated: counted support past the evaluated
            # count, or counted correct past the quoted
            # correct, states counts no run produced, as
            # the full reconciliation below requires when
            # every total is stated.
            if evaluated is not None and support_sum > evaluated:
                raise ValueError("per_intent counts do not match its overall counts")
            if "correct" in report and correct_sum > report["correct"]:
                raise ValueError("per_intent counts do not match its overall counts")
            if evaluated is not None and "correct" in report:
                if counted_intents == len(per_intent_ranking):
                    if support_sum != evaluated or correct_sum != report["correct"]:
                        raise ValueError("per_intent counts do not match its overall counts")
                elif (
                    support_sum > evaluated
                    or correct_sum > report["correct"]
                    # The uncounted records can add at most
                    # one correct each, so counted counts that
                    # leave the overall correct unreachable
                    # describe different records too.
                    or correct_sum + (evaluated - support_sum) < report["correct"]
                ):
                    raise ValueError("per_intent counts do not match its overall counts")
            elif (
                evaluated is not None
                and counted_intents == len(per_intent_ranking)
                and support_sum != evaluated
            ):
                raise ValueError("per_intent counts do not match its overall counts")
            if (
                evaluated is None
                and counted_intents == len(per_intent_ranking)
                and "correct" in report
                and correct_sum != report["correct"]
            ):
                raise ValueError("per_intent counts do not match its overall counts")
            if (
                evaluated is None
                and counted_intents == len(per_intent_ranking)
                and "accuracy" in report
                and abs(
                    _exact_score(report["accuracy"], "accuracy")
                    - Fraction(correct_sum, support_sum)
                )
                > Fraction(1, 5000)
            ):
                raise ValueError("per_intent counts do not match its accuracy")
    if "promotion_blocked" in report and not isinstance(report["promotion_blocked"], bool):
        raise ValueError("promotion_blocked must be a boolean")
    if "regressions" in report and (
        isinstance(report["regressions"], list) or "promotion_blocked" in report
    ):
        # Quoted regressions travel into progress logs,
        # so their entries carry the same inspectable
        # intent and numbers the promotion gate
        # requires: a malformed entry quoted verbatim
        # states a regression nobody can verify. A
        # non-list regressions value beside a stated
        # promotion_blocked verdict is malformed for
        # the same reason, while one stated alone is
        # simply not a ranked list to quote.
        _validate_regression_entries(report["regressions"], "regression")
    if (
        "promotion_blocked" in report
        and isinstance(report.get("regressions"), list)
        and report["promotion_blocked"] != bool(report["regressions"])
    ):
        # promotion_blocked states whether the report's
        # regressions block promotion, so the two must
        # agree: quoting blocked=False beside a stated
        # regression (or blocked=True beside none) would
        # carry a verdict its own regression list denies
        # into the log, as a stored accuracy
        # contradicting its counts would.
        raise ValueError("promotion_blocked does not match its regressions")
    compact: dict[str, Any] = {}
    for key in ("accuracy", "average_score", "case_count", "total", "correct", "promotion_blocked"):
        if key in report:
            compact[key] = report[key]
    # The weakest ranking is quoted in progress logs,
    # so a malformed ranking must fail here instead of
    # travelling into the log as a plausible result: a
    # weakest_intents list names intents (non-empty
    # strings), and a weakest_route names one route.
    # Key presence decides which form the report
    # carries: an empty weakest_intents list is an
    # empty ranking, not a reason to fall through to
    # a route the report ranked separately.
    if "weakest_intents" in report:
        weakest_intents = report["weakest_intents"]
        if not isinstance(weakest_intents, list) or any(
            not isinstance(item, str) or not item.strip()
            for item in weakest_intents
        ):
            raise ValueError(
                "weakest_intents must be a list of non-empty strings"
            )
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for item in weakest_intents
            for char in item
        ):
            # A ranking entry carrying an invisible
            # character names an intent no recomputation
            # can match, so it would travel into the
            # log as a weakest result nobody can verify,
            # as with per_intent names above.
            raise ValueError(
                "weakest_intents must not contain invisible characters"
            )
        if any(
            _is_blank_rendering(char)
            for item in weakest_intents
            for char in item
        ):
            # A ranking entry carrying a blank-rendering
            # character shows as the clean spelling in
            # listings yet names an intent no
            # recomputation can match, so it would
            # travel into the log as a weakest result
            # nobody can verify the same way.
            raise ValueError(
                "weakest_intents must not contain blank-rendering characters"
            )
        if any(_contains_unassigned_or_private_use(item) for item in weakest_intents):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # compares as a different intent, as a
            # blank-rendering character does above.
            raise ValueError("weakest_intents must not contain unassigned or private-use characters")
        if any(_contains_orphan_mark(item) for item in weakest_intents):
            # An orphan combining mark renders on a
            # placeholder or vanishes in listings yet
            # compares as a different intent the
            # same way.
            raise ValueError("weakest_intents must not contain orphan combining marks")
        if any(
            char in _CYRILLIC_LOOKALIKE_LETTERS
            for item in weakest_intents
            for char in item
        ):
            # A ranking entry carrying a Cyrillic
            # lookalike letter reads as the Latin letter
            # or digit it resembles in listings yet
            # names an intent no recomputation can
            # match, so it would travel into the log as
            # a weakest result nobody can verify the
            # same way.
            raise ValueError(
                "weakest_intents must not contain Cyrillic lookalike impersonator characters"
            )
        if any(
            char in _GREEK_LOOKALIKE_LETTERS
            for item in weakest_intents
            for char in item
        ):
            # A ranking entry carrying a Greek lookalike
            # letter reads as the Latin letter it
            # resembles in listings yet names an intent
            # no recomputation can match, so it would
            # travel into the log as a weakest result
            # nobody can verify the same way.
            raise ValueError(
                "weakest_intents must not contain Greek lookalike impersonator characters"
            )
        if any(_contains_fullwidth(item) for item in weakest_intents):
            # A ranking entry carrying a fullwidth
            # letter or digit reads as the ASCII
            # spelling in listings yet names an intent
            # no recomputation can match, so it would
            # travel into the log as a weakest result
            # nobody can verify the same way.
            raise ValueError(
                "weakest_intents must not contain fullwidth impersonator characters"
            )
        for item in weakest_intents:
            family = _compatibility_impostor_family(item)
            if family is not None:
                # A ranking entry carrying a
                # compatibility-folding form reads as
                # the plain spelling in listings yet
                # names an intent no recomputation can
                # match, so it would travel into the
                # log as a weakest result nobody can
                # verify the same way.
                raise ValueError(
                    f"weakest_intents must not contain {family} impersonator characters"
                )
            family = _lookalike_letter_family(item)
            if family is not None:
                # A lookalike letter reads as the plain
                # Latin letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a compatibility-folding form does.
                raise ValueError(
                    f"weakest_intents must not contain {family} impersonator characters"
                )
            if _contains_dot_impostor(item):
                # A dot-shaped character reads as the dot
                # separator in listings yet names an intent
                # no recomputation can match, so it would
                # travel into the log as a weakest result
                # nobody can verify the same way a
                # lookalike letter does.
                raise ValueError(
                    "weakest_intents must not contain dot impersonator characters"
                )
            if _contains_slash_impostor(item):
                # A slash-shaped character reads as the
                # slash separator in listings yet names an
                # intent no recomputation can match, so it
                # would travel into the log as a weakest
                # result nobody can verify the same way a
                # dot impostor does.
                raise ValueError(
                    "weakest_intents must not contain slash impersonator characters"
                )
            if _contains_dash_impostor(item):
                # A dash-shaped character reads as the
                # hyphen separator in listings yet names
                # an intent no recomputation can match,
                # so it would travel into the log as a
                # weakest result nobody can verify the
                # same way a lookalike letter does. A
                # plain hyphen-minus stays valid:
                # hyphenated intent names use it.
                raise ValueError(
                    "weakest_intents must not contain dash impersonator characters"
                )
            if _contains_underscore_impostor(item):
                # A non-ASCII underscore reads as the
                # separator underscore in listings yet
                # compares as a different identity, so it
                # impersonates the underscored spelling
                # the same way a dash impostor does.
                raise ValueError(
                    "weakest_intents must not contain underscore impersonator characters"
                )
            if _contains_quote_impostor(item):
                # A typographic quote reads as the quote
                # character in listings yet compares as a
                # different identity, so it impersonates
                # the quoted spelling the same way an
                # underscore impostor does.
                raise ValueError(
                    "weakest_intents must not contain quote impersonator characters"
                )
            if _contains_asterisk_impostor(item):
                # An asterisk-shaped symbol reads as the glob
                # wildcard in listings yet compares as a
                # different identity, so it impersonates the
                # wildcard spelling the same way a quote
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain asterisk impersonator characters"
                )
            if _contains_parenthesis_impostor(item):
                # A parenthesis-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way an asterisk
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain parenthesis impersonator characters"
                )
            if _contains_bracket_impostor(item):
                # A bracket-shaped ornament reads as the grouping
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # grouped spelling the same way a parenthesis
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain bracket impersonator characters"
                )
            if _contains_brace_impostor(item):
                # A brace-shaped ornament reads as the expansion
                # character in listings yet compares as a
                # different identity, so it impersonates the
                # expanded spelling the same way a bracket
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain brace impersonator characters"
                )
            if _contains_angle_impostor(item):
                # An angle-shaped ornament reads as the redirection
                # bracket in listings yet compares as a
                # different identity, so it impersonates the
                # redirected spelling the same way a brace
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain angle impersonator characters"
                )
            if _contains_colon_impostor(item):
                # A colon-shaped character reads as the colon
                # separator in listings yet compares as a different
                # identity, so it impersonates the colon spelling
                # the same way an angle impostor does.
                raise ValueError(
                    "weakest_intents must not contain colon impersonator characters"
                )
            if _contains_semicolon_impostor(item):
                # A semicolon-shaped character reads as the semicolon
                # separator in listings yet compares as a different
                # identity, so it impersonates the semicolon spelling
                # the same way an angle impostor does.
                raise ValueError(
                    "weakest_intents must not contain semicolon impersonator characters"
                )
            if _contains_comma_impostor(item):
                # A comma-shaped character reads as the list separator in
                # listings yet compares as a different identity, so it
                # impersonates the comma spelling the same way a semicolon
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain comma impersonator characters"
                )
            if _contains_pipe_impostor(item):
                # A pipe-shaped character reads as the shell pipe
                # separator in listings yet compares as a different
                # identity, so it impersonates the piped spelling the
                # same way a semicolon impostor does.
                raise ValueError(
                    "weakest_intents must not contain pipe impersonator characters"
                )
            if _contains_tilde_impostor(item):
                # A tilde-shaped character reads as the home directory
                # marker in listings yet compares as a different
                # identity, so it impersonates the tilded spelling the
                # same way a pipe impostor does.
                raise ValueError(
                    "weakest_intents must not contain tilde impersonator characters"
                )
            if _contains_caret_impostor(item):
                # A caret-shaped character reads as the pattern anchor
                # in listings yet compares as a different identity, so
                # it impersonates the anchored spelling the same way a
                # tilde impostor does.
                raise ValueError(
                    "weakest_intents must not contain caret impersonator characters"
                )
            if _contains_hash_impostor(item):
                # A hash-shaped character reads as the fragment marker
                # in listings yet compares as a different identity, so
                # it impersonates the hashed spelling the same way a
                # caret impostor does.
                raise ValueError(
                    "weakest_intents must not contain hash impersonator characters"
                )
            if _contains_ampersand_impostor(item):
                # An ampersand-shaped character reads as the query
                # separator in listings yet compares as a different
                # identity, so it impersonates the joined spelling the
                # same way a hash impostor does.
                raise ValueError(
                    "weakest_intents must not contain ampersand impersonator characters"
                )
            if _contains_question_impostor(item):
                # A question-shaped character reads as the query
                # marker in listings yet compares as a different
                # identity, so it impersonates the questioned spelling
                # the same way an ampersand impostor does.
                raise ValueError(
                    "weakest_intents must not contain question impersonator characters"
                )
            if _contains_exclamation_impostor(item):
                # An exclamation-shaped character reads as the history
                # expansion mark in listings yet compares as a
                # different identity, so it impersonates the exclaimed
                # spelling the same way a question impostor does.
                raise ValueError(
                    "weakest_intents must not contain exclamation impersonator characters"
                )
            if _contains_plus_impostor(item):
                # A plus-shaped character reads as the joining mark in
                # listings yet compares as a different identity, so it
                # impersonates the joined spelling the same way an
                # exclamation impostor does.
                raise ValueError(
                    "weakest_intents must not contain plus impersonator characters"
                )
            if _contains_cross_impostor(item):
                # A cross-shaped character reads as the letter x
                # joining mark in listings yet compares as a different
                # identity, so it impersonates the crossed spelling
                # the same way a plus impostor does.
                raise ValueError(
                    "weakest_intents must not contain cross impersonator characters"
                )
            if _contains_division_impostor(item):
                # A division-shaped character reads as the slash
                # separator in listings yet compares as a different
                # identity, so it impersonates the divided spelling
                # the same way a cross impostor does.
                raise ValueError(
                    "weakest_intents must not contain division impersonator characters"
                )
            if _contains_grave_impostor(item):
                # A grave-shaped character reads as the shell
                # substitution backtick in listings yet compares as a
                # different identity, so it impersonates the quoted
                # spelling the same way a division impostor does.
                raise ValueError(
                    "weakest_intents must not contain grave impersonator characters"
                )
            if _contains_dollar_impostor(item):
                # A dollar-shaped character reads as the currency marker in
                # listings yet compares as a different identity, so it
                # impersonates the dollar spelling the same way a grave
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain dollar impersonator characters"
                )
            if _contains_percent_impostor(item):
                # A percent-shaped character reads as the format marker in
                # listings yet compares as a different identity, so it
                # impersonates the percent spelling the same way a dollar
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain percent impersonator characters"
                )
            if _contains_equals_impostor(item):
                # An equals-shaped character reads as the assignment
                # separator in listings yet compares as a different
                # identity, so it impersonates the assigned spelling the
                # same way a percent impostor does.
                raise ValueError(
                    "weakest_intents must not contain equals impersonator characters"
                )
            if _contains_at_impostor(item):
                # An at-shaped character reads as the mention marker in
                # listings yet compares as a different identity, so it
                # impersonates the mentioned spelling the same way an equals
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain at-sign impersonator characters"
                )
            if _contains_backslash_impostor(item):
                # A backslash-shaped character reads as the path separator
                # in listings yet compares as a different identity, so it
                # impersonates the pathed spelling the same way an at-sign
                # impostor does.
                raise ValueError(
                    "weakest_intents must not contain backslash impersonator characters"
                )
            if any(char.isspace() and char != " " for char in item):
                # A non-plain-space whitespace character
                # renders as a plain space in listings yet
                # compares as a different identity, so it
                # impersonates the spaced spelling the same
                # way a backslash impostor does. Plain
                # spaces stay valid: multi-word names use
                # them, as the accuracy labels already
                # reject the same characters.
                raise ValueError(
                    "weakest_intents must not contain whitespace impersonator characters"
                )
            if _contains_decomposed(item):
                # A decomposed spelling renders as the
                # composed spelling in listings yet
                # compares as a different identity, so it
                # impersonates the composed spelling the
                # same way a whitespace impostor does, as
                # the accuracy labels already reject it.
                raise ValueError(
                    "weakest_intents must not contain decomposed impersonator characters"
                )
        # A ranking names each intent once: letter case
        # and whitespace runs fold the way intent names
        # fold across reports, so "chat" beside " Chat "
        # ranks one intent twice and must fail here
        # instead of travelling into the log.
        folded = [_fold_intent_name(item) for item in weakest_intents]
        if len(set(folded)) != len(folded):
            raise ValueError("weakest_intents must not repeat an intent")
        if per_intent_ranking is not None:
            # The ranking ranks the report's measured
            # intents, so it must name each of them once
            # and in the order their accuracies rank:
            # a ranking naming an intent the report never
            # measured, omitting one it did, or placing a
            # stronger intent first would travel into the
            # log as a weakest result its own breakdown
            # denies.
            if set(folded) != set(per_intent_ranking):
                raise ValueError("weakest_intents does not match its per_intent intents")
            if all(support is not None for _, _, support in per_intent_ranking.values()):
                # Rank on the raw accuracy, then larger
                # support, then name, as accuracy_report
                # ranks: two intents can both report 0.9
                # while their raw accuracies differ, and
                # the weaker one must still rank first.
                expected_order = [
                    folded_name
                    for folded_name, _ in sorted(
                        per_intent_ranking.items(),
                        # Break ties on the folded name,
                        # as accuracy_report ranks: the
                        # stored spelling is display only,
                        # so a tie broken on it would
                        # reject the ranking accuracy_report
                        # itself produced when letter case
                        # orders the spellings the other way.
                        key=lambda item: (item[1][1], -item[1][2], item[0]),
                    )
                ]
                if folded != expected_order:
                    raise ValueError("weakest_intents does not match its per_intent ranking")
            else:
                # Accuracy-only entries state rounded
                # accuracies, so only an inversion beyond
                # four-decimal rounding denies the ranking:
                # a nearer inversion can hide a raw order
                # the stored values round away.
                for ranked_first, ranked_next in pairwise(folded):
                    if (
                        per_intent_ranking[ranked_first][1]
                        - per_intent_ranking[ranked_next][1]
                        > Fraction(1, 5000)
                    ):
                        raise ValueError("weakest_intents does not match its per_intent ranking")
        if weakest_intents:
            compact["weakest"] = weakest_intents[:3]
    elif "weakest_route" in report:
        weakest_route = report["weakest_route"]
        if not isinstance(weakest_route, str) or not weakest_route.strip():
            raise ValueError("weakest_route must be a non-empty string")
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in weakest_route
        ):
            # A weakest route carrying an invisible
            # character names a route no recomputation
            # can match, so it would travel into the
            # log as a result nobody can verify, as
            # with intent names above.
            raise ValueError(
                "weakest_route must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in weakest_route):
            # A weakest route carrying a blank-rendering
            # character shows as the clean spelling in
            # listings yet names a route no recomputation
            # can match, so it would travel into the log
            # as a result nobody can verify the same way.
            raise ValueError(
                "weakest_route must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(weakest_route):
            # An unassigned or private-use character
            # shows as a box or blank in listings yet
            # compares as a different route, as a
            # blank-rendering character does above.
            raise ValueError("weakest_route must not contain unassigned or private-use characters")
        if _contains_orphan_mark(weakest_route):
            # An orphan combining mark renders on a
            # placeholder or vanishes in listings yet
            # compares as a different route the
            # same way.
            raise ValueError("weakest_route must not contain orphan combining marks")
        if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in weakest_route):
            # A weakest route carrying a Cyrillic
            # lookalike letter reads as the Latin letter
            # or digit it resembles in listings yet
            # names a route no recomputation can match,
            # so it would travel into the log as a result
            # nobody can verify the same way.
            raise ValueError(
                "weakest_route must not contain Cyrillic lookalike impersonator characters"
            )
        if any(char in _GREEK_LOOKALIKE_LETTERS for char in weakest_route):
            # A weakest route carrying a Greek lookalike
            # letter reads as the Latin letter it
            # resembles in listings yet names a route no
            # recomputation can match, so it would travel
            # into the log as a result nobody can verify
            # the same way.
            raise ValueError(
                "weakest_route must not contain Greek lookalike impersonator characters"
            )
        if _contains_fullwidth(weakest_route):
            # A weakest route carrying a fullwidth
            # letter or digit reads as the ASCII
            # spelling in listings yet names a route
            # no recomputation can match, so it would
            # travel into the log as a result nobody
            # can verify the same way.
            raise ValueError(
                "weakest_route must not contain fullwidth impersonator characters"
            )
        family = _compatibility_impostor_family(weakest_route)
        if family is not None:
            # A weakest route carrying a
            # compatibility-folding form reads as the
            # plain spelling in listings yet names a
            # route no recomputation can match, so it
            # would travel into the log as a result
            # nobody can verify the same way.
            raise ValueError(
                f"weakest_route must not contain {family} impersonator characters"
            )
        family = _lookalike_letter_family(weakest_route)
        if family is not None:
            # A lookalike letter reads as the plain
            # Latin letter it resembles in listings yet
            # compares as a different identity, so it
            # impersonates the plain spelling the same
            # way a compatibility-folding form does.
            raise ValueError(
                f"weakest_route must not contain {family} impersonator characters"
            )
        if _contains_dot_impostor(weakest_route):
            # A dot-shaped character reads as the dot
            # separator in listings yet names a route no
            # recomputation can match, so it would travel
            # into the log as a result nobody can verify
            # the same way a lookalike letter does.
            raise ValueError(
                "weakest_route must not contain dot impersonator characters"
            )
        if _contains_slash_impostor(weakest_route):
            # A slash-shaped character reads as the slash
            # separator in listings yet names a route no
            # recomputation can match, so it would travel
            # into the log as a result nobody can verify
            # the same way a dot impostor does.
            raise ValueError(
                "weakest_route must not contain slash impersonator characters"
            )
        if _contains_dash_impostor(weakest_route):
            # A dash-shaped character reads as the
            # hyphen separator in listings yet names
            # a route no recomputation can match, so
            # it would travel into the log as a result
            # nobody can verify the same way a
            # lookalike letter does. A plain
            # hyphen-minus stays valid: hyphenated
            # route names use it.
            raise ValueError(
                "weakest_route must not contain dash impersonator characters"
            )
        if _contains_underscore_impostor(weakest_route):
            # A non-ASCII underscore reads as the
            # separator underscore in listings yet
            # compares as a different identity, so it
            # impersonates the underscored spelling
            # the same way a dash impostor does.
            raise ValueError(
                "weakest_route must not contain underscore impersonator characters"
            )
        if _contains_quote_impostor(weakest_route):
            # A typographic quote reads as the quote
            # character in listings yet compares as a
            # different identity, so it impersonates
            # the quoted spelling the same way an
            # underscore impostor does.
            raise ValueError(
                "weakest_route must not contain quote impersonator characters"
            )
        if _contains_asterisk_impostor(weakest_route):
            # An asterisk-shaped symbol reads as the glob
            # wildcard in listings yet compares as a
            # different identity, so it impersonates the
            # wildcard spelling the same way a quote
            # impostor does.
            raise ValueError(
                "weakest_route must not contain asterisk impersonator characters"
            )
        if _contains_parenthesis_impostor(weakest_route):
            # A parenthesis-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way an asterisk
            # impostor does.
            raise ValueError(
                "weakest_route must not contain parenthesis impersonator characters"
            )
        if _contains_bracket_impostor(weakest_route):
            # A bracket-shaped ornament reads as the grouping
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # grouped spelling the same way a parenthesis
            # impostor does.
            raise ValueError(
                "weakest_route must not contain bracket impersonator characters"
            )
        if _contains_brace_impostor(weakest_route):
            # A brace-shaped ornament reads as the expansion
            # character in listings yet compares as a
            # different identity, so it impersonates the
            # expanded spelling the same way a bracket
            # impostor does.
            raise ValueError(
                "weakest_route must not contain brace impersonator characters"
            )
        if _contains_angle_impostor(weakest_route):
            # An angle-shaped ornament reads as the redirection
            # bracket in listings yet compares as a
            # different identity, so it impersonates the
            # redirected spelling the same way a brace
            # impostor does.
            raise ValueError(
                "weakest_route must not contain angle impersonator characters"
            )
        if _contains_colon_impostor(weakest_route):
            # A colon-shaped character reads as the colon
            # separator in listings yet compares as a different
            # identity, so it impersonates the colon spelling
            # the same way an angle impostor does.
            raise ValueError(
                "weakest_route must not contain colon impersonator characters"
            )
        if _contains_semicolon_impostor(weakest_route):
            # A semicolon-shaped character reads as the semicolon
            # separator in listings yet compares as a different
            # identity, so it impersonates the semicolon spelling
            # the same way an angle impostor does.
            raise ValueError(
                "weakest_route must not contain semicolon impersonator characters"
            )
        if _contains_comma_impostor(weakest_route):
            # A comma-shaped character reads as the list separator in
            # listings yet compares as a different identity, so it
            # impersonates the comma spelling the same way a semicolon
            # impostor does.
            raise ValueError(
                "weakest_route must not contain comma impersonator characters"
            )
        if _contains_pipe_impostor(weakest_route):
            # A pipe-shaped character reads as the shell pipe
            # separator in listings yet compares as a different
            # identity, so it impersonates the piped spelling the same
            # way a semicolon impostor does.
            raise ValueError(
                "weakest_route must not contain pipe impersonator characters"
            )
        if _contains_tilde_impostor(weakest_route):
            # A tilde-shaped character reads as the home directory
            # marker in listings yet compares as a different identity,
            # so it impersonates the tilded spelling the same way a
            # pipe impostor does.
            raise ValueError(
                "weakest_route must not contain tilde impersonator characters"
            )
        if _contains_caret_impostor(weakest_route):
            # A caret-shaped character reads as the pattern anchor in
            # listings yet compares as a different identity, so it
            # impersonates the anchored spelling the same way a tilde
            # impostor does.
            raise ValueError(
                "weakest_route must not contain caret impersonator characters"
            )
        if _contains_hash_impostor(weakest_route):
            # A hash-shaped character reads as the fragment marker in
            # listings yet compares as a different identity, so it
            # impersonates the hashed spelling the same way a caret
            # impostor does.
            raise ValueError(
                "weakest_route must not contain hash impersonator characters"
            )
        if _contains_ampersand_impostor(weakest_route):
            # An ampersand-shaped character reads as the query
            # separator in listings yet compares as a different
            # identity, so it impersonates the joined spelling the
            # same way a hash impostor does.
            raise ValueError(
                "weakest_route must not contain ampersand impersonator characters"
            )
        if _contains_question_impostor(weakest_route):
            # A question-shaped character reads as the query marker in
            # listings yet compares as a different identity, so it
            # impersonates the questioned spelling the same way an
            # ampersand impostor does.
            raise ValueError(
                "weakest_route must not contain question impersonator characters"
            )
        if _contains_exclamation_impostor(weakest_route):
            # An exclamation-shaped character reads as the history
            # expansion mark in listings yet compares as a different
            # identity, so it impersonates the exclaimed spelling the
            # same way a question impostor does.
            raise ValueError(
                "weakest_route must not contain exclamation impersonator characters"
            )
        if _contains_plus_impostor(weakest_route):
            # A plus-shaped character reads as the joining mark in
            # listings yet compares as a different identity, so it
            # impersonates the joined spelling the same way an
            # exclamation impostor does.
            raise ValueError(
                "weakest_route must not contain plus impersonator characters"
            )
        if _contains_cross_impostor(weakest_route):
            # A cross-shaped character reads as the letter x joining
            # mark in listings yet compares as a different identity,
            # so it impersonates the crossed spelling the same way a
            # plus impostor does.
            raise ValueError(
                "weakest_route must not contain cross impersonator characters"
            )
        if _contains_division_impostor(weakest_route):
            # A division-shaped character reads as the slash separator
            # in listings yet compares as a different identity, so it
            # impersonates the divided spelling the same way a cross
            # impostor does.
            raise ValueError(
                "weakest_route must not contain division impersonator characters"
            )
        if _contains_grave_impostor(weakest_route):
            # A grave-shaped character reads as the shell substitution
            # backtick in listings yet compares as a different
            # identity, so it impersonates the quoted spelling the
            # same way a division impostor does.
            raise ValueError(
                "weakest_route must not contain grave impersonator characters"
            )
        if _contains_dollar_impostor(weakest_route):
            # A dollar-shaped character reads as the currency marker in
            # listings yet compares as a different identity, so it
            # impersonates the dollar spelling the same way a grave impostor
            # does.
            raise ValueError(
                "weakest_route must not contain dollar impersonator characters"
            )
        if _contains_percent_impostor(weakest_route):
            # A percent-shaped character reads as the format marker in
            # listings yet compares as a different identity, so it
            # impersonates the percent spelling the same way a dollar
            # impostor does.
            raise ValueError(
                "weakest_route must not contain percent impersonator characters"
            )
        if _contains_equals_impostor(weakest_route):
            # An equals-shaped character reads as the assignment separator in
            # listings yet compares as a different identity, so it
            # impersonates the assigned spelling the same way a percent
            # impostor does.
            raise ValueError(
                "weakest_route must not contain equals impersonator characters"
            )
        if _contains_at_impostor(weakest_route):
            # An at-shaped character reads as the mention marker in listings
            # yet compares as a different identity, so it impersonates the
            # mentioned spelling the same way an equals impostor does.
            raise ValueError(
                "weakest_route must not contain at-sign impersonator characters"
            )
        if _contains_backslash_impostor(weakest_route):
            # A backslash-shaped character reads as the path separator in
            # listings yet compares as a different identity, so it
            # impersonates the pathed spelling the same way an at-sign
            # impostor does.
            raise ValueError(
                "weakest_route must not contain backslash impersonator characters"
            )
        if any(char.isspace() and char != " " for char in weakest_route):
            # A non-plain-space whitespace character
            # renders as a plain space in listings yet
            # compares as a different identity, so it
            # impersonates the spaced spelling the same
            # way a backslash impostor does. Plain
            # spaces stay valid: multi-word names use
            # them, as the accuracy labels already
            # reject the same characters.
            raise ValueError(
                "weakest_route must not contain whitespace impersonator characters"
            )
        if _contains_decomposed(weakest_route):
            # A decomposed spelling renders as the
            # composed spelling in listings yet
            # compares as a different identity, so it
            # impersonates the composed spelling the
            # same way a whitespace impostor does, as
            # the accuracy labels already reject it.
            raise ValueError(
                "weakest_route must not contain decomposed impersonator characters"
            )
        if "by_route" in report:
            # The route ranking ranks the report's route
            # counts, so the quoted weakest route must be
            # the route those counts rank first and the
            # counts must add up to the quoted total, as
            # the method ranking already requires of a
            # mistake summary.
            by_route = report["by_route"]
            if not isinstance(by_route, dict) or not by_route:
                raise ValueError("by_route must be a non-empty route count mapping")
            folded_counts: dict[str, int] = {}
            for route_name, route_count in by_route.items():
                if not isinstance(route_name, str) or not route_name.strip():
                    raise ValueError("by_route route names must be non-empty strings")
                if any(
                    unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
                    for char in route_name
                ):
                    # An invisible character splits one
                    # route's counts into two groups
                    # nobody can tell apart, so the
                    # quoted weakest route could rank
                    # counts no recomputation matches.
                    raise ValueError(
                        "by_route route names must not contain invisible characters"
                    )
                if any(_is_blank_rendering(char) for char in route_name):
                    # A blank-rendering character shows
                    # as nothing in listings yet splits
                    # one route's counts into two groups
                    # nobody can tell apart the same way.
                    raise ValueError(
                        "by_route route names must not contain blank-rendering characters"
                    )
                if _contains_unassigned_or_private_use(route_name):
                    # An unassigned or private-use character
                    # shows as a box or blank in listings yet
                    # compares as a different route, as a
                    # blank-rendering character does above.
                    raise ValueError("by_route route names must not contain unassigned or private-use characters")
                if _contains_orphan_mark(route_name):
                    # An orphan combining mark renders on a
                    # placeholder or vanishes in listings yet
                    # compares as a different route the
                    # same way.
                    raise ValueError("by_route route names must not contain orphan combining marks")
                if any(char in _CYRILLIC_LOOKALIKE_LETTERS for char in route_name):
                    # A Cyrillic lookalike letter reads
                    # as the Latin letter or digit it
                    # resembles in listings yet splits
                    # one route's counts into two groups
                    # nobody can tell apart the same way.
                    raise ValueError(
                        "by_route route names must not contain Cyrillic lookalike impersonator characters"
                    )
                if any(char in _GREEK_LOOKALIKE_LETTERS for char in route_name):
                    # A Greek lookalike letter reads as
                    # the Latin letter it resembles in
                    # listings yet splits one route's
                    # counts into two groups nobody can
                    # tell apart the same way.
                    raise ValueError(
                        "by_route route names must not contain Greek lookalike impersonator characters"
                    )
                if _contains_fullwidth(route_name):
                    # A fullwidth letter or digit reads
                    # as the ASCII letter or digit in
                    # listings yet splits one route's
                    # counts into two groups nobody can
                    # tell apart the same way.
                    raise ValueError(
                        "by_route route names must not contain fullwidth impersonator characters"
                    )
                family = _compatibility_impostor_family(route_name)
                if family is not None:
                    # A compatibility-folding form reads
                    # as the plain spelling in listings
                    # yet splits one route's counts into
                    # two groups nobody can tell apart
                    # the same way.
                    raise ValueError(
                        f"by_route route names must not contain {family} impersonator characters"
                    )
                family = _lookalike_letter_family(route_name)
                if family is not None:
                    # A lookalike letter reads as the plain
                    # Latin letter it resembles in listings yet
                    # compares as a different identity, so it
                    # impersonates the plain spelling the same
                    # way a compatibility-folding form does.
                    raise ValueError(
                        f"by_route route names must not contain {family} impersonator characters"
                    )
                if _contains_dot_impostor(route_name):
                    # A dot-shaped character reads as the
                    # dot separator in listings yet splits
                    # one route's counts into two groups
                    # nobody can tell apart the same way a
                    # lookalike letter does.
                    raise ValueError(
                        "by_route route names must not contain dot impersonator characters"
                    )
                if _contains_slash_impostor(route_name):
                    # A slash-shaped character reads as the
                    # slash separator in listings yet splits
                    # one route's counts into two groups
                    # nobody can tell apart the same way a
                    # dot impostor does.
                    raise ValueError(
                        "by_route route names must not contain slash impersonator characters"
                    )
                if _contains_dash_impostor(route_name):
                    # A dash-shaped character reads as the
                    # hyphen separator in listings yet splits
                    # one route's counts into two groups
                    # nobody can tell apart the same way a
                    # lookalike letter does. A plain
                    # hyphen-minus stays valid: hyphenated
                    # route names use it.
                    raise ValueError(
                        "by_route route names must not contain dash impersonator characters"
                    )
                if _contains_underscore_impostor(route_name):
                    # A non-ASCII underscore reads as the
                    # separator underscore in listings yet
                    # compares as a different identity, so it
                    # impersonates the underscored spelling
                    # the same way a dash impostor does.
                    raise ValueError(
                        "by_route route names must not contain underscore impersonator characters"
                    )
                if _contains_quote_impostor(route_name):
                    # A typographic quote reads as the quote
                    # character in listings yet compares as a
                    # different identity, so it impersonates
                    # the quoted spelling the same way an
                    # underscore impostor does.
                    raise ValueError(
                        "by_route route names must not contain quote impersonator characters"
                    )
                if _contains_asterisk_impostor(route_name):
                    # An asterisk-shaped symbol reads as the glob
                    # wildcard in listings yet compares as a
                    # different identity, so it impersonates the
                    # wildcard spelling the same way a quote
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain asterisk impersonator characters"
                    )
                if _contains_parenthesis_impostor(route_name):
                    # A parenthesis-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way an asterisk
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain parenthesis impersonator characters"
                    )
                if _contains_bracket_impostor(route_name):
                    # A bracket-shaped ornament reads as the grouping
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # grouped spelling the same way a parenthesis
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain bracket impersonator characters"
                    )
                if _contains_brace_impostor(route_name):
                    # A brace-shaped ornament reads as the expansion
                    # character in listings yet compares as a
                    # different identity, so it impersonates the
                    # expanded spelling the same way a bracket
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain brace impersonator characters"
                    )
                if _contains_angle_impostor(route_name):
                    # An angle-shaped ornament reads as the redirection
                    # bracket in listings yet compares as a
                    # different identity, so it impersonates the
                    # redirected spelling the same way a brace
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain angle impersonator characters"
                    )
                if _contains_colon_impostor(route_name):
                    # A colon-shaped character reads as the colon
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the colon spelling
                    # the same way an angle impostor does.
                    raise ValueError(
                        "by_route route names must not contain colon impersonator characters"
                    )
                if _contains_semicolon_impostor(route_name):
                    # A semicolon-shaped character reads as the semicolon
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the semicolon spelling
                    # the same way an angle impostor does.
                    raise ValueError(
                        "by_route route names must not contain semicolon impersonator characters"
                    )
                if _contains_comma_impostor(route_name):
                    # A comma-shaped character reads as the list separator
                    # in listings yet compares as a different identity, so
                    # it impersonates the comma spelling the same way a
                    # semicolon impostor does.
                    raise ValueError(
                        "by_route route names must not contain comma impersonator characters"
                    )
                if _contains_pipe_impostor(route_name):
                    # A pipe-shaped character reads as the shell pipe
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the piped
                    # spelling the same way a semicolon impostor does.
                    raise ValueError(
                        "by_route route names must not contain pipe impersonator characters"
                    )
                if _contains_tilde_impostor(route_name):
                    # A tilde-shaped character reads as the home
                    # directory marker in listings yet compares as a
                    # different identity, so it impersonates the
                    # tilded spelling the same way a pipe impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain tilde impersonator characters"
                    )
                if _contains_caret_impostor(route_name):
                    # A caret-shaped character reads as the pattern
                    # anchor in listings yet compares as a different
                    # identity, so it impersonates the anchored
                    # spelling the same way a tilde impostor does.
                    raise ValueError(
                        "by_route route names must not contain caret impersonator characters"
                    )
                if _contains_hash_impostor(route_name):
                    # A hash-shaped character reads as the fragment
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the hashed spelling
                    # the same way a caret impostor does.
                    raise ValueError(
                        "by_route route names must not contain hash impersonator characters"
                    )
                if _contains_ampersand_impostor(route_name):
                    # An ampersand-shaped character reads as the query
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # joined spelling the same way a hash impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain ampersand impersonator characters"
                    )
                if _contains_question_impostor(route_name):
                    # A question-shaped character reads as the query
                    # marker in listings yet compares as a different
                    # identity, so it impersonates the questioned
                    # spelling the same way an ampersand impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain question impersonator characters"
                    )
                if _contains_exclamation_impostor(route_name):
                    # An exclamation-shaped character reads as the
                    # history expansion mark in listings yet compares
                    # as a different identity, so it impersonates the
                    # exclaimed spelling the same way a question
                    # impostor does.
                    raise ValueError(
                        "by_route route names must not contain exclamation impersonator characters"
                    )
                if _contains_plus_impostor(route_name):
                    # A plus-shaped character reads as the joining
                    # mark in listings yet compares as a different
                    # identity, so it impersonates the joined spelling
                    # the same way an exclamation impostor does.
                    raise ValueError(
                        "by_route route names must not contain plus impersonator characters"
                    )
                if _contains_cross_impostor(route_name):
                    # A cross-shaped character reads as the letter x
                    # joining mark in listings yet compares as a
                    # different identity, so it impersonates the
                    # crossed spelling the same way a plus impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain cross impersonator characters"
                    )
                if _contains_division_impostor(route_name):
                    # A division-shaped character reads as the slash
                    # separator in listings yet compares as a
                    # different identity, so it impersonates the
                    # divided spelling the same way a cross impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain division impersonator characters"
                    )
                if _contains_grave_impostor(route_name):
                    # A grave-shaped character reads as the shell
                    # substitution backtick in listings yet compares
                    # as a different identity, so it impersonates the
                    # quoted spelling the same way a division impostor
                    # does.
                    raise ValueError(
                        "by_route route names must not contain grave impersonator characters"
                    )
                if _contains_dollar_impostor(route_name):
                    # A dollar-shaped character reads as the currency marker
                    # in listings yet compares as a different identity, so
                    # it impersonates the dollar spelling the same way a
                    # grave impostor does.
                    raise ValueError(
                        "by_route route names must not contain dollar impersonator characters"
                    )
                if _contains_percent_impostor(route_name):
                    # A percent-shaped character reads as the format marker
                    # in listings yet compares as a different identity, so
                    # it impersonates the percent spelling the same way a
                    # dollar impostor does.
                    raise ValueError(
                        "by_route route names must not contain percent impersonator characters"
                    )
                if _contains_equals_impostor(route_name):
                    # An equals-shaped character reads as the assignment
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the assigned spelling the
                    # same way a percent impostor does.
                    raise ValueError(
                        "by_route route names must not contain equals impersonator characters"
                    )
                if _contains_at_impostor(route_name):
                    # An at-shaped character reads as the mention marker in
                    # listings yet compares as a different identity, so it
                    # impersonates the mentioned spelling the same way an
                    # equals impostor does.
                    raise ValueError(
                        "by_route route names must not contain at-sign impersonator characters"
                    )
                if _contains_backslash_impostor(route_name):
                    # A backslash-shaped character reads as the path
                    # separator in listings yet compares as a different
                    # identity, so it impersonates the pathed spelling the
                    # same way an at-sign impostor does.
                    raise ValueError(
                        "by_route route names must not contain backslash impersonator characters"
                    )
                if any(char.isspace() and char != " " for char in route_name):
                    # A non-plain-space whitespace character
                    # renders as a plain space in listings yet
                    # compares as a different identity, so it
                    # impersonates the spaced spelling the same
                    # way a backslash impostor does. Plain
                    # spaces stay valid: multi-word names use
                    # them, as the accuracy labels already
                    # reject the same characters.
                    raise ValueError(
                        "by_route route names must not contain whitespace impersonator characters"
                    )
                if _contains_decomposed(route_name):
                    # A decomposed spelling renders as the
                    # composed spelling in listings yet
                    # compares as a different identity, so it
                    # impersonates the composed spelling the
                    # same way a whitespace impostor does, as
                    # the accuracy labels already reject it.
                    raise ValueError(
                        "by_route route names must not contain decomposed impersonator characters"
                    )
                if _fold_intent_name(route_name) in folded_counts:
                    raise ValueError(f"by_route route {route_name} is duplicated")
                if isinstance(route_count, bool) or not isinstance(route_count, int) or route_count <= 0:
                    raise ValueError(f"by_route count for {route_name} must be a positive integer")
                folded_counts[_fold_intent_name(route_name)] = route_count
            if "total" in report and sum(folded_counts.values()) != report["total"]:
                raise ValueError("by_route counts do not match its total")
            # Rank tied counts on the folded route
            # name, as the mistake summary ranks: the
            # stored spelling is display only, so a
            # tie broken on it would name a different
            # weakest route when letter case orders
            # the spellings the other way.
            expected_route = min(
                by_route.items(),
                key=lambda item: (-item[1], _fold_intent_name(item[0])),
            )[0]
            if _fold_intent_name(weakest_route) != _fold_intent_name(expected_route):
                raise ValueError("weakest_route does not match its by_route counts")
        compact["weakest"] = weakest_route
    # Only lists slice into a top three: a mapping or a
    # bare string under these keys is not a ranked list,
    # and slicing it would crash the summary or report
    # its first characters as if they were entries.
    if isinstance(report.get("confusion_pairs"), list):
        # Quoted confusions travel into progress logs,
        # so their entries carry the same inspectable
        # labels and counts the weakest ranking
        # requires: a malformed pair quoted verbatim
        # states a confusion nobody can verify.
        _validate_confusion_pairs(
            report["confusion_pairs"],
            per_intent_ranking,
            evaluated,
            report.get("correct"),
        )
        if report["confusion_pairs"]:
            compact["top_confusions"] = report["confusion_pairs"][:3]
    if isinstance(report.get("regressions"), list) and report["regressions"]:
        compact["regressions"] = report["regressions"][:3]
    dedup = report.get("dedup")
    if isinstance(dedup, dict):
        removed = dedup.get("removed", 0)
        if isinstance(removed, bool) or not isinstance(removed, int) or removed < 0:
            raise ValueError("dedup removed must be a non-negative integer")
        for dedup_key in ("input", "kept"):
            if dedup_key in dedup:
                dedup_value = dedup[dedup_key]
                if (
                    isinstance(dedup_value, bool)
                    or not isinstance(dedup_value, int)
                    or dedup_value < 0
                ):
                    raise ValueError(f"dedup {dedup_key} must be a non-negative integer")
        if "input" in dedup and "kept" in dedup:
            # Dedupe accounts for every input case as
            # kept or removed: counts that do not add
            # up state a dedupe nobody ran, and quoting
            # only the removed count would hide it.
            if dedup["input"] != dedup["kept"] + removed:
                raise ValueError("dedup counts do not add up")
        if (
            "kept" in dedup
            and "case_count" in report
            and report["case_count"] != dedup["kept"]
        ):
            # case_count counts the kept cases an
            # evaluation ran: a dedup block keeping a
            # different number states two sizes for one
            # run, as case_count against total does.
            raise ValueError("dedup kept does not match case_count")
        if "duplicates" in dedup:
            # The duplicates list names every removed
            # case: a list shorter or longer than the
            # removed count states a dedupe nobody ran,
            # and quoting only the removed count would
            # hide it.
            if not isinstance(dedup["duplicates"], list):
                raise ValueError("dedup duplicates must be a list")
            if len(dedup["duplicates"]) != removed:
                raise ValueError("dedup duplicates do not match its removed count")
        compact["duplicates_removed"] = removed
    gate = report.get("gate")
    if isinstance(gate, dict) and "accepted" in gate:
        if not isinstance(gate["accepted"], bool):
            raise ValueError("gate accepted must be a boolean")
        # The quoted verdict must agree with the
        # evidence the gate itself carries, as a
        # stored accuracy must agree with its counts:
        # an accepted verdict beside failed tests or
        # stated regressions, or a delta its scores
        # deny, would travel into the log as a
        # promotion nobody granted.
        if "tests_passed" in gate:
            if not isinstance(gate["tests_passed"], bool):
                raise ValueError("gate tests_passed must be a boolean")
            if gate["accepted"] and not gate["tests_passed"]:
                raise ValueError("gate accepted does not match its tests_passed")
        if "regressions" in gate:
            if not isinstance(gate["regressions"], list):
                raise ValueError("gate regressions must be a list")
            # The gate's regressions are the evidence
            # its verdict rests on, so their entries
            # carry the same inspectable intent and
            # numbers quoted regressions require: a
            # malformed entry beside a rejected
            # verdict states a rejection nobody can
            # verify, and beside an accepted one it
            # would fail the mismatch below on an
            # entry nobody could inspect.
            _validate_regression_entries(gate["regressions"], "gate regression")
            if gate["accepted"] and gate["regressions"]:
                raise ValueError("gate accepted does not match its regressions")
        gate_scores: dict[str, Fraction] = {}
        for score_key in (
            "baseline_accuracy",
            "candidate_accuracy",
            "baseline_score",
            "candidate_score",
        ):
            if score_key in gate:
                gate_scores[score_key] = _exact_score(gate[score_key], f"gate {score_key}")
        if "delta" in gate:
            delta_value = gate["delta"]
            if isinstance(delta_value, bool) or not isinstance(
                delta_value, (int, float, Decimal, Fraction)
            ):
                raise ValueError("gate delta must be a finite number")
            if isinstance(delta_value, float) and not math.isfinite(delta_value):
                raise ValueError("gate delta must be a finite number")
            if isinstance(delta_value, Decimal) and not delta_value.is_finite():
                raise ValueError("gate delta must be a finite number")
            if not -1 <= delta_value <= 1:
                raise ValueError("gate delta must be between -1 and 1")
            if isinstance(delta_value, float):
                # A float delta states a decimal
                # quantity, so its exact value is the
                # decimal it spells, as in the gates.
                delta_exact = Fraction(Decimal(str(delta_value)))
            elif (
                isinstance(delta_value, Decimal)
                and delta_value.as_tuple().exponent < -10_000
            ):
                delta_exact = Fraction(float(delta_value))
            else:
                delta_exact = Fraction(delta_value)
            for baseline_key, candidate_key in (
                ("baseline_accuracy", "candidate_accuracy"),
                ("baseline_score", "candidate_score"),
            ):
                if baseline_key in gate_scores and candidate_key in gate_scores and (
                    abs(
                        delta_exact
                        - (gate_scores[candidate_key] - gate_scores[baseline_key])
                    )
                    > Fraction(1, 5000)
                ):
                    raise ValueError("gate delta does not match its scores")
        compact["gate_accepted"] = gate["accepted"]
    return compact
