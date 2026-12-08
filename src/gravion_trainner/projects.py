from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Device names some filesystems reserve: an identity
# carrying one (with or without an extension) opens
# the device instead of a file wherever identities
# join paths, so it can never name a project there.
_RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{number}" for number in range(1, 10)}
    | {f"LPT{number}" for number in range(1, 10)}
)


def _is_reserved_device_name(identity: str) -> bool:
    return identity.split(".", 1)[0].upper() in _RESERVED_DEVICE_NAMES


def _is_blank_rendering(char: str) -> bool:
    # Variation selectors, the combining grapheme
    # joiner and filler letters render as nothing
    # (or only restyle a neighbour) yet carry mark
    # or letter categories, so the invisible
    # category check in ProjectSpec never sees
    # them: an identity carrying one shows as the
    # clean spelling in listings while comparing
    # as a different project.
    code = ord(char)
    return (
        char in "\u034f\u115f\u1160\u2800\u3164\uffa0"
        or 0x180B <= code <= 0x180D
        or code == 0x180F
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
    )


@dataclass(frozen=True)
class ProjectSpec:
    name: str
    role: str
    description: str
    capabilities: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in ("name", "role", "description"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Project {field_name} must be a non-empty string")
            # Invisible characters are
            # invisible in every listing, so a name
            # carrying one can impersonate a clean
            # name while comparing as a different
            # project: reject them instead of
            # folding them away silently.
            if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value):
                raise ValueError(
                    f"Project {field_name} must not contain invisible characters"
                )
            # Name and role are identities matched
            # across reports: a path separator splits
            # one identity into path segments, so a
            # name carrying one files as a different
            # project wherever identities join paths.
            # The description is free text and keeps
            # its slashes.
            if field_name in ("name", "role") and ("/" in value or "\\" in value):
                raise ValueError(
                    f"Project {field_name} must not contain path separators"
                )
            # Identity fields fold like capabilities
            # below: whitespace runs collapse and
            # canonically equivalent spellings unify, so
            # "gravion  ai" beside "gravion ai" (or a
            # decomposed accent beside its composed form)
            # names one project, not two spellings of it.
            folded_value = " ".join(unicodedata.normalize("NFC", value).split())
            if field_name in ("name", "role"):
                # A bare dot segment carries no
                # separator yet still resolves as a
                # path segment wherever identities
                # join paths, so it files as the
                # current or parent directory instead
                # of naming a project.
                if folded_value in (".", ".."):
                    raise ValueError(
                        f"Project {field_name} must not be a dot segment"
                    )
                # Punctuation alone names nothing: an
                # identity with no letter or digit
                # cannot be matched, listed or spoken
                # as a project name.
                if not any(char.isalnum() for char in folded_value):
                    raise ValueError(
                        f"Project {field_name} must contain a letter or digit"
                    )
                # A reserved device name opens the
                # device instead of a file wherever
                # identities join paths, so it files
                # as hardware instead of naming a
                # project.
                if _is_reserved_device_name(folded_value):
                    raise ValueError(
                        f"Project {field_name} must not be a reserved device name"
                    )
                # A leading dot hides the identity as
                # a dotfile and a trailing dot is
                # stripped by some filesystems, so
                # either spelling files as a different
                # project than the one named.
                if folded_value.startswith(".") or folded_value.endswith("."):
                    raise ValueError(
                        f"Project {field_name} must not start or end with a dot"
                    )
                # A colon splits an identity into a
                # drive or stream name on some
                # filesystems, so it files as a
                # different project wherever identities
                # join paths.
                if ":" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain a colon"
                    )
                # A glob wildcard matches other
                # identities wherever identities join
                # search patterns, so it can never name
                # one project exactly. A bracket
                # expression is a wildcard too: "[ab]"
                # matches either letter, not the
                # bracketed text itself.
                if any(char in folded_value for char in "*?[]"):
                    raise ValueError(
                        f"Project {field_name} must not contain glob wildcards"
                    )
                # A shell metacharacter splits one
                # identity into separate commands or
                # substitutions wherever identities join
                # command lines, so it can never name
                # one project exactly there.
                if any(char in folded_value for char in ";|&$`<>"):
                    raise ValueError(
                        f"Project {field_name} must not contain shell metacharacters"
                    )
                # Parentheses group shell commands and
                # braces expand one word into several, so
                # either spelling splits one identity
                # wherever identities join command lines.
                if any(char in folded_value for char in "(){}"):
                    raise ValueError(
                        f"Project {field_name} must not contain shell grouping or expansion characters"
                    )
                # A leading tilde expands to a home
                # directory and a hash at a word start
                # comments out the rest of a command
                # line, so either spelling files as
                # something other than the named project.
                if folded_value.startswith("~") or folded_value.startswith("#") or " #" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain shell expansion or comment markers"
                    )
                # A leading hyphen is read as a command
                # flag wherever identities join command
                # lines, so it files as an option instead
                # of naming a project. An internal hyphen
                # stays valid.
                if folded_value.startswith("-"):
                    raise ValueError(
                        f"Project {field_name} must not start with a hyphen"
                    )
                # A quote splits one identity into
                # quoted and unquoted parts wherever
                # identities join command lines or
                # quoted report fields, so it can never
                # name one project exactly there.
                if "'" in folded_value or '"' in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain quote characters"
                    )
                # An exclamation mark expands shell
                # history in interactive shells, so
                # it rewrites the identity wherever
                # identities join command lines.
                if "!" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain history expansion characters"
                    )
                # An equals sign splits an identity
                # into a key and value wherever
                # identities join assignments or
                # key-value report fields, so it
                # can never name one project exactly
                # there.
                if "=" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain assignment characters"
                    )
                # A percent sign starts a format
                # substitution wherever identities
                # join format strings or encoded
                # fields, so it rewrites the identity
                # instead of naming one project there.
                if "%" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain format characters"
                    )
                # A comma separates list entries
                # wherever identities join
                # comma-separated report fields, so
                # it splits one identity into two
                # entries instead of naming one
                # project there.
                if "," in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain list separator characters"
                    )
                # An at sign splits an identity into
                # a name and a host wherever
                # identities join addresses or
                # scoped report fields, so it can
                # never name one project exactly
                # there.
                if "@" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain address separator characters"
                    )
                # A plus sign decodes to a space
                # wherever identities join encoded
                # fields, so it reads back as two
                # words instead of naming one
                # project there.
                if "+" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain encoded space characters"
                    )
                # A caret anchors a pattern wherever
                # identities join search patterns, so
                # it matches a position instead of
                # naming one project exactly there.
                if "^" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain pattern anchor characters"
                    )
                # A tilde anywhere expands or marks
                # a backup wherever identities join
                # paths or command lines, not only
                # at the start, so it files as
                # something other than the named
                # project there.
                if "~" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain home expansion characters"
                    )
                # A trailing separator joins the
                # identity to an empty final segment
                # wherever identities join paths or
                # report fields, so it names a
                # segment that is not there.
                if folded_value.endswith(("-", "_")):
                    raise ValueError(
                        f"Project {field_name} must not end with separator characters"
                    )
                # A leading underscore marks the
                # identity as a private or hidden
                # name wherever identities join
                # listings, so it files as an
                # internal entry instead of naming
                # a project. An internal underscore
                # stays valid.
                if folded_value.startswith("_"):
                    raise ValueError(
                        f"Project {field_name} must not start with an underscore"
                    )
                # A repeated separator reads as one
                # separator in listings yet compares
                # as a different identity, so it
                # impersonates the single-separator
                # spelling instead of naming one
                # project.
                if any(
                    pair in folded_value
                    for pair in ("--", "__", "-_", "_-")
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain repeated separator characters"
                    )
                # A hash starts a comment or fragment
                # wherever identities join paths,
                # command lines or addresses, not
                # only at the start, so the rest of
                # the identity is dropped there.
                if "#" in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain comment marker characters"
                    )
                # A non-ASCII dash reads as the
                # separator hyphen in listings yet
                # compares as a different identity,
                # so it impersonates the hyphenated
                # spelling instead of naming one
                # project. The ASCII hyphen stays
                # valid. The minus sign is a math
                # symbol, not dash punctuation, and
                # the hyphen bullet is other
                # punctuation, so both are named
                # explicitly.
                if any(
                    (unicodedata.category(char) == "Pd" and char != "-")
                    or char in "\u2212\u2043"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain dash impersonator characters"
                    )
                # A non-ASCII underscore reads as the
                # separator underscore in listings yet
                # compares as a different identity, so
                # it impersonates the underscored
                # spelling instead of naming one
                # project. The double low line is
                # other punctuation, not connector
                # punctuation, yet reads as a doubled
                # underscore, so it is named here too.
                # The ASCII underscore stays valid.
                if any(
                    (unicodedata.category(char) == "Pc" and char != "_")
                    or char == "\u2017"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain underscore impersonator characters"
                    )
                # A non-ASCII dot reads as the dot
                # separator in listings yet compares
                # as a different identity, so it
                # impersonates the dotted spelling
                # instead of naming one project, and
                # a leading one hides the identity
                # as a dotfile lookalike. The ASCII
                # dot stays valid.
                if any(
                    char in "\uFF0E\u2024\u3002\uFE52\uFF61"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain dot impersonator characters"
                    )
                # A slash-shaped symbol reads as the
                # path separator in listings yet
                # compares as a different identity,
                # so it impersonates the slashed
                # spelling instead of naming one
                # project. These spellings never fold
                # to the ASCII slash, so the path and
                # compatibility checks above never
                # see them.
                if any(
                    char in "\u2044\u2215\u2571\u2572\u29F5\u29F6\u29F7\u29F8"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain slash impersonator characters"
                    )
                # A backslash-shaped symbol reads as
                # the path separator in listings yet
                # compares as a different identity,
                # so it impersonates the separated
                # spelling instead of naming one
                # project. The set minus never folds
                # to the ASCII backslash, so the path
                # and compatibility checks above
                # never see it; the fullwidth reverse
                # solidus does fold, so the
                # compatibility check names it first.
                if any(
                    char in "\u2216"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain backslash impersonator characters"
                    )
                # A colon-shaped modifier reads as
                # the drive or stream separator in
                # listings yet compares as a
                # different identity, so it
                # impersonates the colon spelling
                # instead of naming one project.
                # These spellings never fold to the
                # ASCII colon, so the colon and
                # compatibility checks above never
                # see them.
                if any(
                    char in "\u02f8\u02f6\u02d0\u02d1\ua789\u0589\u2236"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain colon impersonator characters"
                    )
                # A separator beside a dot names an
                # empty segment between them wherever
                # identities join paths or dotted
                # report fields, so it files as a
                # segment that is not there instead
                # of naming one project. A dot
                # between letters stays valid.
                if any(
                    pair in folded_value
                    for pair in ("-.", ".-", "_.", "._")
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain dot-adjacent separator characters"
                    )
                # A repeated dot names an empty
                # segment between the dots wherever
                # identities join paths or dotted
                # report fields, so it files as a
                # segment that is not there instead
                # of naming one project. A single
                # dot between letters stays valid.
                if ".." in folded_value:
                    raise ValueError(
                        f"Project {field_name} must not contain repeated dot characters"
                    )
                # A pipe-shaped letter or symbol
                # reads as the shell pipe separator
                # in listings yet compares as a
                # different identity, so it
                # impersonates the piped spelling
                # instead of naming one project.
                # These spellings never fold to the
                # ASCII pipe, so the shell and
                # compatibility checks above never
                # see them.
                if any(
                    char in "\u01c0\u2223\u02c8\u02cc\u2016\u23b8\u2758"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain pipe impersonator characters"
                    )
                # A tilde-shaped modifier reads as
                # the home-directory marker in
                # listings yet compares as a
                # different identity, so it
                # impersonates the tilde spelling
                # instead of naming one project.
                # These spellings never fold to the
                # ASCII tilde, so the shell and
                # compatibility checks above never
                # see them.
                if any(
                    char in "\u02dc\u223c\ufe4b\u223d"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain tilde impersonator characters"
                    )
                # A typographic quote reads as the
                # quote character in listings yet
                # compares as a different identity,
                # so it impersonates the quoted
                # spelling instead of naming one
                # project. The low quotes, the
                # modifier-letter turned comma and
                # apostrophe and the fullwidth quotes
                # are listed here too, so they are
                # named as quotes instead of passing
                # through or failing under the spacing
                # modifier or compatibility checks
                # below; the guillemets, reversed and
                # heavy quotes, Hebrew geresh and
                # reversed primes are listed as well.
                # Most of these spellings never fold
                # to an ASCII quote, so the quote and
                # compatibility checks above never
                # see them; the fullwidth quotes do
                # fold, so they are named here, ahead
                # of the compatibility check below,
                # to give them the quote verdict
                # instead of the separator one.
                if any(
                    char in "\u00ab\u00bb\u02b9\u02ba\u02bb\u02bc\u05f3\u05f4\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2032\u2033\u275b\u275c\u275d\u275e\u275f\u2760\u2e42\u301d\u301e\u301f\uff02\uff07"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain quote impersonator characters"
                    )
                # An asterisk-shaped symbol reads as
                # the glob wildcard in listings yet
                # compares as a different identity,
                # so it impersonates the wildcard
                # spelling instead of naming one
                # project. The low asterisk, asterisk
                # operator and heavy asterisk never
                # fold to the ASCII asterisk, so the
                # glob and compatibility checks above
                # never see them; the fullwidth
                # asterisk does fold to it, so it is
                # named here, ahead of the
                # compatibility check below, to give
                # it the asterisk verdict instead of
                # the separator one.
                if any(
                    char in "\u204e\u2217\u2731\uff0a"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain asterisk impersonator characters"
                    )
                # An equals-shaped symbol reads as
                # the assignment separator in
                # listings yet compares as a
                # different identity, so it
                # impersonates the assigned spelling
                # instead of naming one project.
                # These spellings never fold to the
                # ASCII equals sign, so the
                # assignment and compatibility
                # checks above never see them.
                if any(
                    char in "\u2248\u2261\u2550"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain equals impersonator characters"
                    )
                # A percent-shaped symbol reads as
                # the format marker in listings yet
                # compares as a different identity,
                # so it impersonates the encoded
                # spelling instead of naming one
                # project. These spellings never
                # fold to the ASCII percent sign,
                # so the format and compatibility
                # checks above never see them.
                if any(
                    char in "\u066a\u2030\u2031"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain percent impersonator characters"
                    )
                # A caret-shaped symbol reads as
                # the pattern anchor in listings
                # yet compares as a different
                # identity, so it impersonates
                # the anchored spelling instead
                # of naming one project. These
                # spellings never fold to the
                # ASCII caret, so the anchor and
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u02c4\u02c6\u2038\u2303"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain caret impersonator characters"
                    )
                # An angle-shaped symbol reads as
                # a redirection bracket in
                # listings yet compares as a
                # different identity, so it
                # impersonates the redirected
                # spelling instead of naming one
                # project. The CJK angle brackets,
                # double angle brackets,
                # mathematical angle brackets and
                # curved angle brackets are listed
                # here too, so they are named as
                # angles instead of passing
                # through. These spellings never
                # fold to the ASCII angle
                # brackets, so the shell and
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u2039\u203a\u02c2\u02c3\u276e\u276f\u3008\u3009\u300a\u300b\u27e8\u27e9\u29fc\u29fd"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain angle impersonator characters"
                    )
                # A semicolon-shaped symbol reads
                # as the shell command separator
                # in listings yet compares as a
                # different identity, so it
                # impersonates the separated
                # spelling instead of naming one
                # project. These spellings never
                # fold to the ASCII semicolon, so
                # the shell and compatibility
                # checks above never see them.
                if any(
                    char in "\u061b\u1364\u204f\u236e\u2e35"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain semicolon impersonator characters"
                    )
                # A comma-shaped symbol reads as
                # the list separator in listings
                # yet compares as a different
                # identity, so it impersonates
                # the separated spelling instead
                # of naming one project. These
                # spellings never fold to the
                # ASCII comma, so the list
                # separator and compatibility
                # checks above never see them.
                if any(
                    char in "\u060c\u066c\u2e41\u3001\u2e32\u2e34\uff64"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain comma impersonator characters"
                    )
                # A question-shaped symbol reads
                # as the glob wildcard in listings
                # yet compares as a different
                # identity, so it impersonates
                # the wildcard spelling instead
                # of naming one project. These
                # spellings never fold to the
                # ASCII question mark, so the
                # glob and compatibility checks
                # above never see them.
                if any(
                    char in "\u00bf\u061f\u2e2e\u203d"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain question mark impersonator characters"
                    )
                # An exclamation-shaped symbol
                # reads as the shell history
                # expansion mark in listings yet
                # compares as a different
                # identity, so it impersonates
                # the expanded spelling instead
                # of naming one project. These
                # spellings never fold to the
                # ASCII exclamation mark, so the
                # shell and compatibility checks
                # above never see them.
                if any(
                    char in "\u01c3\u1944\u2e51\u2e53\u00a1"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain exclamation impersonator characters"
                    )
                # An ampersand-shaped symbol
                # reads as the shell background
                # separator in listings yet
                # compares as a different
                # identity, so it impersonates
                # the separated spelling instead
                # of naming one project. These
                # spellings never fold to the
                # ASCII ampersand, so the shell
                # and compatibility checks above
                # never see them.
                if any(
                    char in "\u214b\u204a"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain ampersand impersonator characters"
                    )
                # A hash-shaped symbol reads as
                # the comment or fragment marker
                # in listings yet compares as a
                # different identity, so it
                # impersonates the marked
                # spelling instead of naming one
                # project. These spellings never
                # fold to the ASCII hash, so the
                # comment marker and
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u266f\u2317"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain hash impersonator characters"
                    )
                # A parenthesis-shaped ornament
                # reads as the shell grouping
                # character in listings yet
                # compares as a different
                # identity, so it impersonates
                # the grouped spelling instead
                # of naming one project. The
                # fullwidth parentheses and the
                # fullwidth white parentheses
                # are listed here too, so they
                # are named as parentheses
                # instead of passing through or
                # failing under the compatibility
                # check below. Most of these
                # spellings never fold to an
                # ASCII parenthesis, so the
                # grouping and compatibility
                # checks above never see them;
                # the fullwidth parentheses do
                # fold, so they are named here,
                # ahead of the compatibility
                # check below, to give them the
                # parenthesis verdict instead of
                # the separator one.
                if any(
                    char in "\u2768\u2769\u27ee\u27ef\u2985\u2986\u2e28\u2e29\uff08\uff09\uff5f\uff60"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain parenthesis impersonator characters"
                    )
                # A bracket-shaped ornament reads
                # as the shell grouping character
                # in listings yet compares as a
                # different identity, so it
                # impersonates the grouped
                # spelling instead of naming one
                # project. The lenticular,
                # tortoise-shell and fullwidth
                # brackets are listed here too,
                # so they are named as brackets
                # instead of passing through or
                # failing under the compatibility
                # check below. Most of these
                # spellings never fold to an
                # ASCII bracket, so the grouping
                # and compatibility checks above
                # never see them; the fullwidth
                # brackets do fold, so they are
                # named here, ahead of the
                # compatibility check below, to
                # give them the bracket verdict
                # instead of the separator one.
                if any(
                    char in "\u2772\u2773\u27e6\u27e7\u298b\u298c\u2e26\u2e27\u301a\u301b\uff3b\uff3d\u3010\u3011\u3014\u3015\u3016\u3017"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain bracket impersonator characters"
                    )
                # A brace-shaped ornament reads
                # as the shell expansion
                # character in listings yet
                # compares as a different
                # identity, so it impersonates
                # the expanded spelling instead
                # of naming one project. The
                # fullwidth braces are listed
                # here too, so they are named
                # as braces instead of failing
                # under the compatibility check
                # below. Most of these spellings
                # never fold to an ASCII brace,
                # so the expansion and
                # compatibility checks above
                # never see them; the fullwidth
                # braces do fold, so they are
                # named here, ahead of the
                # compatibility check below, to
                # give them the brace verdict
                # instead of the separator one.
                if any(
                    char in "\u2774\u2775\u2983\u2984\uff5b\uff5d"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain brace impersonator characters"
                    )
                # A plus-shaped symbol reads as
                # the joining mark in listings
                # yet compares as a different
                # identity, so it impersonates
                # the joined spelling instead of
                # naming one project. These
                # spellings never fold to an
                # ASCII plus, so the joining and
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u2795\u271a\u271b\u229e"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain plus impersonator characters"
                    )
                # A cross-shaped symbol reads as
                # the letter x joining mark in
                # listings yet compares as a
                # different identity, so it
                # impersonates the x-joined
                # spelling instead of naming one
                # project. These spellings never
                # fold to an ASCII x, so the
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u2715\u2716\u00d7\u2a2f\u2629\u271c"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain cross impersonator characters"
                    )
                # A division-shaped symbol reads
                # as the slash separator in
                # listings yet compares as a
                # different identity, so it
                # impersonates the slashed
                # spelling instead of naming one
                # project. These spellings never
                # fold to an ASCII slash, so the
                # path and compatibility checks
                # above never see them.
                if any(
                    char in "\u00f7\u27cc"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain division impersonator characters"
                    )
                # A grave-shaped modifier reads
                # as the shell substitution
                # backtick in listings yet
                # compares as a different
                # identity, so it impersonates
                # the substituted spelling
                # instead of naming one
                # project. These spellings never
                # fold to an ASCII backtick, so
                # the shell and compatibility
                # checks above never see them.
                if any(
                    char in "\u02cb\u02ce\u02f4\u02f5\u2035"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain backtick impersonator characters"
                    )
                # A bullet-shaped symbol reads
                # as the dot separator in
                # listings yet compares as a
                # different identity, so it
                # impersonates the dotted
                # spelling instead of naming
                # one project. These spellings
                # never fold to an ASCII dot,
                # so the dot and compatibility
                # checks above never see them.
                if any(
                    char in "\u00b7\u2022\u2027\u22c5\u30fb"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain bullet impersonator characters"
                    )
                # An ellipsis-shaped symbol reads
                # as the repeated dot separator
                # in listings yet compares as a
                # different identity, so it
                # impersonates the repeated-dot
                # spelling instead of naming one
                # project. The repeated dot check
                # above never sees it: the stated
                # spelling carries one ellipsis
                # character, not two ASCII dots.
                if any(
                    char in "\u2025\u2026\u22ef"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain ellipsis impersonator characters"
                    )
                # A star-shaped symbol reads as
                # the asterisk glob wildcard in
                # listings yet compares as a
                # different identity, so it
                # impersonates the wildcard
                # spelling instead of naming one
                # project. These spellings never
                # fold to the ASCII asterisk, so
                # the glob and compatibility
                # checks above never see them.
                if any(
                    char in "\u2605\u2606\u2726\u2727\u2732\u2733\u2734\u2735"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain star impersonator characters"
                    )
                # A check-shaped symbol reads
                # as a passed or failed status
                # marker in listings yet
                # compares as a different
                # identity, so it impersonates
                # a status verdict instead of
                # naming one project. These
                # spellings never fold to an
                # ASCII letter, so the letter
                # and compatibility checks
                # above never see them.
                if any(
                    char in "\u2610\u2611\u2612\u2713\u2714\u2717\u2718"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain check impersonator characters"
                    )
                # An arrow-shaped symbol reads
                # as a flow or redirect marker
                # in listings yet compares as
                # a different identity, so it
                # impersonates a direction
                # instead of naming one
                # project. These spellings
                # never fold to an ASCII
                # hyphen or angle bracket, so
                # the separator checks above
                # never see them.
                if any(
                    char in "\u2190\u2191\u2192\u2193\u21d0\u21d2"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain arrow impersonator characters"
                    )
                # A geometric shape reads as a
                # decorative badge in listings
                # yet compares as a different
                # identity, so it impersonates
                # a marker instead of naming
                # one project. These spellings
                # never fold to an ASCII
                # letter, so the letter and
                # compatibility checks above
                # never see them.
                if any(
                    char in "\u25a0\u25b2\u25cf\u25c6"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain geometric impersonator characters"
                    )
                # A heart-shaped symbol reads
                # as an endorsement marker in
                # listings yet compares as a
                # different identity, so it
                # impersonates approval instead
                # of naming one project. These
                # spellings never fold to an
                # ASCII letter, so the letter
                # and compatibility checks
                # above never see them.
                if any(
                    char in "\u2661\u2665\u2764"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain heart impersonator characters"
                    )
                # A fullwidth or small currency
                # sign reads as the ASCII sign in
                # listings yet compares as a
                # different identity, so it
                # impersonates the priced
                # spelling instead of naming one
                # project; the rupee sign folds to
                # the plain letters Rs, with no
                # separator for the compatibility
                # check below to name.
                if any(
                    char in "\uff04\ufe69\uffe0\uffe1\uffe5\u20a8"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain currency impersonator characters"
                    )
                # A fullwidth or small at sign
                # reads as the ASCII at sign in
                # listings yet compares as a
                # different identity, so it
                # impersonates the addressed
                # spelling instead of naming one
                # project. These spellings never
                # fold to an ASCII letter, so the
                # letter and compatibility checks
                # above never see them.
                if any(
                    char in "\uff20\ufe6b"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain at sign impersonator characters"
                    )
                # An enclosed letter or digit
                # reads as the plain letter or
                # digit in listings yet compares
                # as a different identity, so it
                # impersonates the plain spelling
                # instead of naming one project.
                # These spellings fold to plain
                # letters and digits, so the
                # separator compatibility check
                # above never sees them.
                if any(
                    "\u2460" <= char <= "\u24ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosed impersonator characters"
                    )
                # A fullwidth letter or digit
                # reads as the ASCII letter or
                # digit in listings yet compares
                # as a different identity, so it
                # impersonates the ASCII spelling
                # instead of naming one project.
                # These spellings fold to ASCII
                # letters and digits, so the
                # separator compatibility check
                # above never sees them.
                if any(
                    "\uff10" <= char <= "\uff19"
                    or "\uff21" <= char <= "\uff3a"
                    or "\uff41" <= char <= "\uff5a"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain fullwidth impersonator characters"
                    )
                # A mathematical alphanumeric
                # letter or digit reads as the
                # plain letter or digit in
                # listings yet compares as a
                # different identity, so it
                # impersonates the plain
                # spelling instead of naming
                # one project. These spellings
                # fold to plain letters and
                # digits, so the separator
                # compatibility check above
                # never sees them.
                if any(
                    "\U0001d400" <= char <= "\U0001d7ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain mathematical impersonator characters"
                    )
                # A superscript or subscript
                # letter or digit reads as the
                # plain letter or digit in
                # listings yet compares as a
                # different identity, so it
                # impersonates the plain
                # spelling instead of naming
                # one project. These spellings
                # fold to plain letters and
                # digits, so the separator
                # compatibility check above
                # never sees them.
                if any(
                    char in "\u00b9\u00b2\u00b3"
                    or "\u2070" <= char <= "\u209f"
                    or "\u1d2c" <= char <= "\u1d6a"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain superscript or subscript impersonator characters"
                    )
                # A Roman numeral reads as the
                # plain letters of the numeral
                # in listings yet compares as
                # a different identity, so it
                # impersonates the letter
                # spelling instead of naming
                # one project. These spellings
                # fold to plain letters, so
                # the separator compatibility
                # check above never sees them.
                if any(
                    "\u2160" <= char <= "\u2188"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain roman numeral impersonator characters"
                    )
                # A vulgar fraction reads as
                # the plain digit-and-slash
                # spelling in listings yet
                # compares as a different
                # identity, so it impersonates
                # the numeric spelling instead
                # of naming one project. These
                # spellings fold to digits and
                # a slash, so the separator
                # compatibility check above
                # never sees them.
                if any(
                    "\u00bc" <= char <= "\u00be"
                    or "\u2150" <= char <= "\u215e"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain fraction impersonator characters"
                    )
                # A letterlike symbol reads as
                # the plain letter or letters
                # it stands for in listings yet
                # compares as a different
                # identity, so it impersonates
                # the letter spelling instead
                # of naming one project. These
                # spellings fold to plain
                # letters, so the separator
                # compatibility check above
                # never sees them.
                if any(
                    "\u2100" <= char <= "\u214f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain letterlike impersonator characters"
                    )
                # A squared letter reads as the
                # plain letter in listings yet
                # compares as a different
                # identity, so it impersonates
                # the plain spelling instead of
                # naming one project. These
                # spellings fold to plain
                # letters, so the separator
                # compatibility check above
                # never sees them.
                if any(
                    "\U0001f130" <= char <= "\U0001f149"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain squared impersonator characters"
                    )
                # An ordinal indicator reads as the plain
                # letter it resembles in listings yet
                # compares as a different identity, so it
                # impersonates the plain spelling the same
                # way a squared letter does, as the
                # accuracy labels already reject both.
                if any(char in "\u00aa\u00ba" for char in folded_value):
                    raise ValueError(
                        f"Project {field_name} must not contain ordinal indicator impersonator characters"
                    )
                # A raised MC, MD or MR sign reads as the
                # plain letters in listings yet compares
                # as a different identity, so it
                # impersonates the plain spelling the same
                # way an ordinal indicator does; the
                # squared check above ends before them.
                if any("\U0001f16a" <= char <= "\U0001f16c" for char in folded_value):
                    raise ValueError(
                        f"Project {field_name} must not contain raised sign impersonator characters"
                    )
                # A negative circled letter reads as
                # the plain letter in listings yet
                # compares as a different identity, so
                # it impersonates the plain spelling
                # instead of naming one project. These
                # spellings never fold to plain
                # letters, so the enclosed and squared
                # checks above never see them.
                if any(
                    "\U0001f150" <= char <= "\U0001f169"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain negative circled impersonator characters"
                    )
                # A negative squared letter reads as
                # the plain letter in listings yet
                # compares as a different identity, so
                # it impersonates the plain spelling
                # instead of naming one project. These
                # spellings never fold to plain
                # letters, so the squared check above
                # never sees them.
                if any(
                    "\U0001f170" <= char <= "\U0001f189"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain negative squared impersonator characters"
                    )
                # A dingbat circled digit reads as
                # the plain digit in listings yet
                # compares as a different identity, so
                # it impersonates the numeric spelling
                # instead of naming one project. These
                # spellings never fold to plain digits,
                # so the enclosed check above never
                # sees them.
                if any(
                    "\u2776" <= char <= "\u2793"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain dingbat circled impersonator characters"
                    )
                # A regional indicator letter reads as
                # the plain letter in listings yet
                # compares as a different identity, so
                # it impersonates the letter spelling
                # instead of naming one project. These
                # spellings never fold to plain
                # letters, so the enclosed and squared
                # checks above never see them.
                if any(
                    "\U0001f1e6" <= char <= "\U0001f1ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain regional indicator impersonator characters"
                    )
                # A combining enclosing mark wraps
                # the letter or digit before it in a
                # circle, square or keycap, so the
                # pair reads as the enclosed spelling
                # in listings yet compares as a
                # different identity. These sequences
                # never fold to the precomposed
                # enclosed characters, so the enclosed
                # check above never sees them. An
                # accent riding on a letter stays
                # valid.
                if any(
                    unicodedata.category(char) == "Me"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosing mark impersonator characters"
                    )
                # A non-ASCII decimal digit reads as
                # the plain digit in listings yet
                # compares as a different identity, so
                # it impersonates the numeric spelling
                # instead of naming one project. These
                # spellings never fold to ASCII digits,
                # so the fullwidth and mathematical
                # checks above never see them. The
                # ASCII digits stay valid.
                if any(
                    unicodedata.category(char) == "Nd"
                    and char not in "0123456789"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain non-ASCII digit impersonator characters"
                    )
                # A small-capital modifier letter
                # reads as the plain capital letter
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings never fold to
                # plain letters, so the superscript
                # check above never sees them.
                if any(
                    "\u1d00" <= char <= "\u1d2b"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain small capital impersonator characters"
                    )
                # A segmented digit reads as the
                # plain digit in listings yet
                # compares as a different identity,
                # so it impersonates the numeric
                # spelling instead of naming one
                # project. These spellings never
                # fold to ASCII digits, so the
                # digit checks above never see
                # them.
                if any(
                    "\U0001fbf0" <= char <= "\U0001fbf9"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain segmented digit impersonator characters"
                    )
                # An enclosed supplement digit
                # reads as the plain digit in
                # listings yet compares as a
                # different identity, so it
                # impersonates the numeric
                # spelling instead of naming one
                # project. These spellings sit
                # outside the enclosed range
                # above, so that check never
                # sees them.
                if any(
                    "\U0001f100" <= char <= "\U0001f10a"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosed supplement digit impersonator characters"
                    )
                # A circled zero variant reads as
                # the plain digit zero in listings
                # yet compares as a different
                # identity, so it impersonates the
                # numeric spelling instead of
                # naming one project. These
                # spellings sit just past the
                # enclosed supplement digit range
                # above, so that check never sees
                # them.
                if any(
                    "\U0001f10b" <= char <= "\U0001f10d"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosed supplement zero impersonator characters"
                    )
                # A phonetic extension letter
                # reads as the plain letter in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter
                # spelling instead of naming one
                # project. These spellings sit
                # past the superscript range
                # above, so that check never
                # sees them.
                if any(
                    "\u1d6b" <= char <= "\u1d7f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain phonetic extension impersonator characters"
                    )
                # An enclosed supplement letter
                # reads as the plain letter in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter
                # spelling instead of naming one
                # project. These spellings sit
                # between the enclosed supplement
                # digit and squared ranges above,
                # so those checks never see them.
                if any(
                    "\U0001f12a" <= char <= "\U0001f12e"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosed supplement letter impersonator characters"
                    )
                # A phonetic extension supplement
                # letter reads as the plain letter
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings sit past the
                # phonetic extension range above,
                # so that check never sees them.
                if any(
                    "\u1d80" <= char <= "\u1d9f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain phonetic extension supplement impersonator characters"
                    )
                # A squared abbreviation reads as
                # the plain letters it stands for
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings sit between the
                # squared and negative circled
                # ranges above, so those checks
                # never see them.
                if any(
                    "\U0001f14a" <= char <= "\U0001f14f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain squared abbreviation impersonator characters"
                    )
                # A modifier letter supplement
                # letter reads as the plain letter
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings sit past the
                # phonetic extension supplement
                # range above, so that check never
                # sees them.
                if any(
                    "\u1da0" <= char <= "\u1dbf"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain modifier letter supplement impersonator characters"
                    )
                # A negative squared abbreviation
                # reads as the plain letters it
                # stands for in listings yet
                # compares as a different identity,
                # so it impersonates the letter
                # spelling instead of naming one
                # project. These spellings sit past
                # the negative squared range above,
                # so that check never sees them.
                if any(
                    "\U0001f18a" <= char <= "\U0001f18f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain negative squared abbreviation impersonator characters"
                    )
                # A squared word reads as the plain
                # letters it stands for in listings
                # yet compares as a different
                # identity, so it impersonates the
                # letter spelling instead of naming
                # one project. These spellings sit
                # past the negative squared
                # abbreviation range above, so that
                # check never sees them.
                if any(
                    "\U0001f190" <= char <= "\U0001f1ac"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain squared word impersonator characters"
                    )
                # A spacing modifier letter reads
                # as the plain letter it modifies
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # A few spellings in this block
                # already fail the separator
                # impersonator checks above, but
                # the rest never fold to plain
                # letters, so those checks never
                # see them.
                if any(
                    "\u02b0" <= char <= "\u02ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain spacing modifier impersonator characters"
                    )
                # A modifier tone letter reads as
                # a plain letter or mark in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings never fold to
                # plain letters, so the letter
                # checks above never see them.
                if any(
                    "\ua700" <= char <= "\ua71f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain modifier tone impersonator characters"
                    )
                # An IPA extension letter reads as
                # the plain letter in listings yet
                # compares as a different identity,
                # so it impersonates the letter
                # spelling instead of naming one
                # project. These spellings sit
                # before the spacing modifier range
                # above, so that check never sees
                # them.
                if any(
                    "\u0250" <= char <= "\u02af"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain IPA extension impersonator characters"
                    )
                # A Latin ligature reads as the
                # plain letters it joins in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings fold only to
                # plain letters, so the
                # compatibility check below never
                # sees them.
                if any(
                    "\ufb00" <= char <= "\ufb06"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain ligature impersonator characters"
                    )
                # An alphabetic presentation form
                # reads as the plain letters it
                # stands for in listings yet
                # compares as a different identity,
                # so it impersonates the letter
                # spelling instead of naming one
                # project. These spellings fold
                # only to plain letters, so the
                # compatibility check below never
                # sees them, and the ligature check
                # above stops at the Latin forms.
                if any(
                    "\ufb13" <= char <= "\ufb4f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain presentation form impersonator characters"
                    )
                # An Arabic presentation form
                # reads as the plain Arabic letter
                # or ligature it stands for in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings fold only to
                # plain Arabic letters, so the
                # compatibility check below never
                # sees them, and the presentation
                # form check above stops at the
                # alphabetic forms.
                if any(
                    "\ufb50" <= char <= "\ufdff"
                    or "\ufe70" <= char <= "\ufeff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain arabic presentation form impersonator characters"
                    )
                # A Latin Extended-E small letter
                # reads as the plain letter in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter
                # spelling instead of naming one
                # project. These spellings never
                # fold to plain letters, so the
                # letter checks above never see
                # them.
                if any(
                    "\uab30" <= char <= "\uab6f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-e impersonator characters"
                    )
                # A Latin Extended-C letter reads
                # as the plain letter in listings
                # yet compares as a different
                # identity, so it impersonates the
                # letter spelling instead of naming
                # one project. These spellings never
                # fold to plain letters, so the
                # letter checks above never see
                # them.
                if any(
                    "\u2c60" <= char <= "\u2c7f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-c impersonator characters"
                    )
                # A Latin Extended-D letter reads
                # as the plain letter in listings
                # yet compares as a different
                # identity, so it impersonates the
                # letter spelling instead of naming
                # one project. These spellings never
                # fold to plain letters, so the
                # letter checks above never see
                # them.
                if any(
                    "\ua720" <= char <= "\ua7ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-d impersonator characters"
                    )
                # A Latin Extended-F modifier
                # letter reads as the plain
                # letter in listings yet compares
                # as a different identity, so it
                # impersonates the letter
                # spelling instead of naming one
                # project. These spellings never
                # fold to plain letters, so the
                # letter checks above never see
                # them.
                if any(
                    "\U00010780" <= char <= "\U000107ba"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-f impersonator characters"
                    )
                # A Latin Extended-G letter reads
                # as the plain letter in listings
                # yet compares as a different
                # identity, so it impersonates
                # the letter spelling instead of
                # naming one project. These
                # spellings never fold to plain
                # letters, so the letter checks
                # above never see them.
                if any(
                    "\U0001df00" <= char <= "\U0001dfff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-g impersonator characters"
                    )
                # A Latin Extended-A letter reads
                # as the plain letter in listings
                # yet compares as a different
                # identity, so it impersonates the
                # letter spelling instead of naming
                # one project. These spellings never
                # fold to plain letters, so the
                # letter checks above never see
                # them.
                if any(
                    "\u0100" <= char <= "\u017f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-a impersonator characters"
                    )
                # A Latin Extended-B letter reads
                # as the plain letter in listings
                # yet compares as a different
                # identity, so it impersonates the
                # letter spelling instead of naming
                # one project. A few click letters
                # in this block already fail the
                # separator impersonator checks
                # above, but the rest never fold to
                # plain letters, so those checks
                # never see them.
                if any(
                    "\u0180" <= char <= "\u024f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended-b impersonator characters"
                    )
                # A Latin Extended Additional
                # letter reads as the plain letter
                # in listings yet compares as a
                # different identity, so it
                # impersonates the letter spelling
                # instead of naming one project.
                # These spellings never fold to
                # plain letters under the NFC fold
                # above (a decomposed spelling
                # composes into this block instead),
                # so the checks above never see
                # them.
                if any(
                    "\u1e00" <= char <= "\u1eff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain latin extended additional impersonator characters"
                    )
                # A squared Latin abbreviation
                # reads as the plain letters or
                # digits it stands for in
                # listings yet compares as a
                # different identity, so it
                # impersonates the letter
                # spelling instead of naming one
                # project. These spellings fold
                # only to plain letters and
                # digits, so the compatibility
                # check below never sees them,
                # and the squared checks above
                # stop at the enclosed supplement
                # ranges.
                if any(
                    "\u3371" <= char <= "\u337a"
                    or "\u3380" <= char <= "\u33df"
                    or char == "\u33ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain squared latin abbreviation impersonator characters"
                    )
                # A vertical presentation form
                # reads as the separator it
                # stands for in listings yet
                # compares as a different
                # identity, so it impersonates
                # the separated spelling instead
                # of naming one project. A few
                # spellings in this block fold
                # to separators the compatibility
                # check below catches, but the
                # ideographic, bracket and
                # ellipsis forms fold only to
                # ideographic punctuation,
                # lenticular brackets or dots,
                # so that check never sees them.
                if any(
                    "\ufe10" <= char <= "\ufe19"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain vertical presentation form impersonator characters"
                    )
                # An enclosed CJK character reads
                # as the circled number or word it
                # stands for in listings yet
                # compares as a different identity,
                # so it impersonates the plain
                # spelling instead of naming one
                # project. The enclosed check above
                # stops at the enclosed
                # alphanumerics block, and circled
                # numbers past twenty fold only to
                # digits, so the compatibility
                # check below never sees them.
                if any(
                    "\u3200" <= char <= "\u32ff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain enclosed CJK impersonator characters"
                    )
                # A CJK vertical form reads as the
                # punctuation or line it stands
                # for in listings yet compares as
                # a different identity, so it
                # impersonates the separated
                # spelling instead of naming one
                # project. The vertical check above
                # stops at the vertical forms
                # block, and the sesame and dashed
                # overline forms fold only to
                # punctuation the compatibility
                # check below never sees.
                if any(
                    "\ufe30" <= char <= "\ufe4f"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain CJK vertical form impersonator characters"
                    )
                # A CJK radical supplement
                # character reads as the ideograph
                # component it stands for in
                # listings yet compares as a
                # different identity, so it
                # impersonates the ideograph
                # spelling instead of naming one
                # project. These forms fold only
                # to ideographs, so the
                # compatibility check below never
                # sees them.
                if any(
                    "\u2e80" <= char <= "\u2eff"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain CJK radical supplement impersonator characters"
                    )
                # A Kangxi radical reads as the
                # ideograph it stands for in
                # listings yet compares as a
                # different identity, so it
                # impersonates the ideograph
                # spelling instead of naming one
                # project. The radical check above
                # stops at the supplement block,
                # and these forms fold only to
                # ideographs, so the
                # compatibility check below never
                # sees them.
                if any(
                    "\u2f00" <= char <= "\u2fdf"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain Kangxi radical impersonator characters"
                    )
                # A halfwidth Katakana form reads
                # as the Katakana syllable it
                # stands for in listings yet
                # compares as a different
                # identity, so it impersonates
                # the Katakana spelling instead
                # of naming one project. The
                # fullwidth check above stops
                # at the fullwidth Latin
                # spellings, and these forms
                # fold only to Katakana, so
                # the compatibility check below
                # never sees them.
                if any(
                    "\uff66" <= char <= "\uff9d"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain halfwidth Katakana impersonator characters"
                    )
                # A small form variant reads as
                # the punctuation or letter it
                # stands for in listings yet
                # compares as a different
                # identity, so it impersonates
                # the plain spelling instead of
                # naming one project. The
                # Arabic presentation form
                # check above starts at the
                # FE70 block, and these forms
                # fold only to punctuation, so
                # the compatibility check below
                # never sees them.
                if any(
                    "\ufe50" <= char <= "\ufe6b"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain small form variant impersonator characters"
                    )
                # A Cyrillic lookalike letter reads
                # as the Latin letter or digit it
                # resembles in listings yet compares
                # as a different identity, so it
                # impersonates the Latin spelling
                # instead of naming one project.
                # Only the letters that look like
                # Latin letters or digits are
                # rejected; other Cyrillic letters
                # stay valid, and these letters
                # fold to nothing Latin, so the
                # compatibility check below never
                # sees them.
                if any(
                    char
                    in "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
                    "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
                    "\u0455\u0456\u0458\u04bb\u0501"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain Cyrillic lookalike impersonator characters"
                    )
                # A Greek lookalike letter reads as
                # the Latin letter it resembles in
                # listings yet compares as a
                # different identity, so it
                # impersonates the Latin spelling
                # instead of naming one project.
                # Only the letters that look like
                # Latin letters are rejected; other
                # Greek letters stay valid, and
                # these letters fold to nothing
                # Latin, so the compatibility check
                # below never sees them.
                if any(
                    char
                    in "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"
                    "\u03b1\u03b3\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c0\u03c1\u03c4\u03c5\u03c7\u03c9"
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain Greek lookalike impersonator characters"
                    )
                # A combining mark with no letter or
                # digit before it has nothing to
                # combine with, so it renders on a
                # dotted placeholder or vanishes in
                # listings while comparing as a
                # different identity. A mark riding
                # on a letter stays valid.
                if any(
                    unicodedata.category(char).startswith("M")
                    and (index == 0 or folded_value[index - 1] in "-_ .")
                    for index, char in enumerate(folded_value)
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain orphan combining marks"
                    )
                # A blank-rendering character shows
                # as nothing in listings yet
                # compares as a different identity,
                # so it impersonates the clean
                # spelling instead of naming one
                # project, and a filler letter alone
                # even passes the letter-or-digit
                # check above while naming nothing.
                # A mark riding on a letter, such
                # as an accent, stays valid.
                if any(_is_blank_rendering(char) for char in folded_value):
                    raise ValueError(
                        f"Project {field_name} must not contain blank-rendering characters"
                    )
                # An unassigned or private-use
                # character has no agreed rendering,
                # so it shows as a box or blank in
                # listings while comparing as a
                # different identity, impersonating
                # the clean spelling instead of
                # naming one project.
                if any(
                    unicodedata.category(char) in ("Cn", "Co")
                    for char in folded_value
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain unassigned or private-use characters"
                    )
                # A compatibility character folds
                # to a separator or metacharacter
                # wherever identities are normalised
                # by other tools, so a fullwidth
                # colon or slash splits the identity
                # there even though the ASCII checks
                # above never see it.
                compatibility_folded = unicodedata.normalize("NFKC", folded_value)
                if compatibility_folded != folded_value and any(
                    char in compatibility_folded
                    for char in "/\\:*?[];|&$`<>(){}~#@+,%^=!\"'"
                ):
                    raise ValueError(
                        f"Project {field_name} must not contain compatibility-folded separator characters"
                    )
            object.__setattr__(self, field_name, folded_value)

        if isinstance(self.capabilities, (str, bytes)) or not isinstance(
            self.capabilities, (tuple, list)
        ):
            raise ValueError("Project capabilities must be a tuple of strings")
        # Judge invisible characters on the stated
        # spellings, before folding: the fold below
        # splits on line and paragraph separators, so
        # checking only the folded text would fold a
        # separator away silently instead of rejecting
        # it, as the identity fields above reject them.
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for capability in self.capabilities
            if isinstance(capability, str)
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain invisible characters"
            )
        # Capabilities are identities too: a path
        # separator splits one capability into path
        # segments wherever capability names join
        # report paths, as with the name and role
        # identities above.
        if any(
            "/" in capability or "\\" in capability
            for capability in self.capabilities
            if isinstance(capability, str)
        ):
            raise ValueError(
                "Project capabilities must not contain path separators"
            )
        # Capabilities fold the way intent and route
        # names fold across the trainer: whitespace runs
        # collapse and canonically equivalent spellings
        # unify, so "web  search" beside "web search"
        # (or a decomposed accent beside its composed
        # form) names one capability twice instead of
        # slipping past the repeat check below as two.
        capabilities = tuple(
            " ".join(unicodedata.normalize("NFC", capability).split())
            if isinstance(capability, str)
            else capability
            for capability in self.capabilities
        )
        if not capabilities or any(
            not isinstance(capability, str) or not capability
            for capability in capabilities
        ):
            raise ValueError("Project capabilities must be non-empty strings")
        # Capabilities join report paths as the name
        # and role identities do, so a bare dot
        # segment resolves as a directory instead of
        # naming a capability.
        if any(capability in (".", "..") for capability in capabilities):
            raise ValueError("Project capabilities must not be dot segments")
        # Punctuation alone names nothing: a
        # capability with no letter or digit cannot
        # be matched or listed as a capability.
        if any(
            not any(char.isalnum() for char in capability)
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must contain a letter or digit"
            )
        # Capabilities join report paths as the name
        # and role identities do, so a reserved
        # device name opens the device instead of
        # naming a capability.
        if any(_is_reserved_device_name(capability) for capability in capabilities):
            raise ValueError(
                "Project capabilities must not be reserved device names"
            )
        # A leading dot hides the capability as a
        # dotfile and a trailing dot is stripped by
        # some filesystems, so either spelling files
        # as a different capability than the one
        # named.
        if any(
            capability.startswith(".") or capability.endswith(".")
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not start or end with a dot"
            )
        # Capabilities join report paths as the name
        # and role identities do, so a colon splits
        # one into a drive or stream name instead of
        # naming a capability.
        if any(":" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain a colon"
            )
        # A glob wildcard matches other capabilities
        # wherever capability names join search
        # patterns, so it can never name one
        # capability exactly. A bracket expression
        # is a wildcard too, as with the identity
        # fields above.
        if any(
            any(char in capability for char in "*?[]")
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain glob wildcards"
            )
        # A shell metacharacter splits one capability
        # into separate commands or substitutions
        # wherever capability names join command
        # lines, as with the identity fields above.
        if any(
            any(char in capability for char in ";|&$`<>")
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain shell metacharacters"
            )
        # Parentheses group shell commands and braces
        # expand one word into several wherever
        # capability names join command lines, as with
        # the identity fields above.
        if any(
            any(char in capability for char in "(){}")
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain shell grouping or expansion characters"
            )
        # A leading tilde expands to a home directory
        # and a hash at a word start comments out the
        # rest of a command line wherever capability
        # names join command lines.
        if any(
            capability.startswith("~")
            or capability.startswith("#")
            or " #" in capability
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain shell expansion or comment markers"
            )
        # A leading hyphen is read as a command flag
        # wherever capability names join command lines,
        # as with the identity fields above. An
        # internal hyphen stays valid.
        if any(capability.startswith("-") for capability in capabilities):
            raise ValueError(
                "Project capabilities must not start with a hyphen"
            )
        # A quote splits one capability into quoted
        # and unquoted parts wherever capability names
        # join command lines or quoted report fields,
        # as with the identity fields above.
        if any(
            "'" in capability or '"' in capability
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain quote characters"
            )
        # An exclamation mark expands shell history
        # wherever capability names join command
        # lines, as with the identity fields above.
        if any("!" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain history expansion characters"
            )
        # An equals sign splits a capability into a
        # key and value wherever capability names
        # join assignments or key-value fields.
        if any("=" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain assignment characters"
            )
        # A percent sign starts a format
        # substitution wherever capability names
        # join format strings or encoded fields.
        if any("%" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain format characters"
            )
        # A comma separates list entries wherever
        # capability names join comma-separated
        # report fields.
        if any("," in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain list separator characters"
            )
        # An at sign splits a capability into a
        # name and a host wherever capability
        # names join addresses or scoped fields.
        if any("@" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain address separator characters"
            )
        # A plus sign decodes to a space wherever
        # capability names join encoded fields,
        # so it reads back as two words there.
        if any("+" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain encoded space characters"
            )
        # A caret anchors a pattern wherever
        # capability names join search patterns,
        # so it matches a position instead of
        # naming one capability exactly there.
        if any("^" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain pattern anchor characters"
            )
        # A tilde anywhere expands or marks a
        # backup wherever capability names join
        # paths or command lines, not only at
        # the start.
        if any("~" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain home expansion characters"
            )
        # A trailing separator joins a capability
        # to an empty final segment wherever
        # capability names join paths or report
        # fields.
        if any(capability.endswith(("-", "_")) for capability in capabilities):
            raise ValueError(
                "Project capabilities must not end with separator characters"
            )
        # A leading underscore marks a capability
        # as a private or hidden name wherever
        # capability names join listings, as with
        # the identity fields above. An internal
        # underscore stays valid.
        if any(capability.startswith("_") for capability in capabilities):
            raise ValueError(
                "Project capabilities must not start with an underscore"
            )
        # A repeated separator reads as one
        # separator in capability listings yet
        # compares as a different capability, as
        # with the identity fields above.
        if any(
            pair in capability
            for capability in capabilities
            for pair in ("--", "__", "-_", "_-")
        ):
            raise ValueError(
                "Project capabilities must not contain repeated separator characters"
            )
        # A hash starts a comment or fragment
        # wherever capability names join paths,
        # command lines or addresses, not only
        # at the start.
        if any("#" in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain comment marker characters"
            )
        # A non-ASCII dash impersonates the
        # separator hyphen in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above. The ASCII hyphen stays valid. The
        # minus sign and the hyphen bullet are not
        # dash punctuation, so both are named
        # explicitly, as above.
        if any(
            (unicodedata.category(char) == "Pd" and char != "-")
            or char in "\u2212\u2043"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain dash impersonator characters"
            )
        # A non-ASCII underscore impersonates the
        # separator underscore in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above, including the double low line,
        # which is other punctuation yet reads
        # as a doubled underscore. The ASCII
        # underscore stays valid.
        if any(
            (unicodedata.category(char) == "Pc" and char != "_")
            or char == "\u2017"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain underscore impersonator characters"
            )
        # A non-ASCII dot impersonates the dot
        # separator in capability listings while
        # comparing as a different capability, as
        # with the identity fields above. The
        # ASCII dot stays valid.
        if any(
            char in "\uFF0E\u2024\u3002\uFE52\uFF61"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain dot impersonator characters"
            )
        # A slash-shaped symbol impersonates the
        # path separator in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            char in "\u2044\u2215\u2571\u2572\u29F5\u29F6\u29F7\u29F8"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain slash impersonator characters"
            )
        # A backslash-shaped symbol impersonates
        # the path separator in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            char in "\u2216"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain backslash impersonator characters"
            )
        # A colon-shaped modifier impersonates
        # the drive or stream separator in
        # capability listings while comparing as
        # a different capability, as with the
        # identity fields above.
        if any(
            char in "\u02f8\u02f6\u02d0\u02d1\ua789\u0589\u2236"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain colon impersonator characters"
            )
        # A separator beside a dot names an
        # empty segment in capability listings,
        # as with the identity fields above. A
        # dot between letters stays valid.
        if any(
            pair in capability
            for capability in capabilities
            for pair in ("-.", ".-", "_.", "._")
        ):
            raise ValueError(
                "Project capabilities must not contain dot-adjacent separator characters"
            )
        # A repeated dot names an empty segment
        # in capability listings, as with the
        # identity fields above. A single dot
        # between letters stays valid.
        if any(".." in capability for capability in capabilities):
            raise ValueError(
                "Project capabilities must not contain repeated dot characters"
            )
        # A pipe-shaped letter or symbol
        # impersonates the shell pipe separator
        # in capability listings while comparing
        # as a different capability, as with the
        # identity fields above.
        if any(
            char in "\u01c0\u2223\u02c8\u02cc\u2016\u23b8\u2758"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain pipe impersonator characters"
            )
        # A tilde-shaped modifier impersonates
        # the home-directory marker in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            char in "\u02dc\u223c\ufe4b\u223d"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain tilde impersonator characters"
            )
        # A typographic quote impersonates the
        # quote character in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above, including the low quotes, the
        # modifier-letter turned comma and
        # apostrophe, the fullwidth quotes and
        # the guillemet, reversed, heavy and
        # geresh quote forms.
        if any(
            char in "\u00ab\u00bb\u02b9\u02ba\u02bb\u02bc\u05f3\u05f4\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2032\u2033\u275b\u275c\u275d\u275e\u275f\u2760\u2e42\u301d\u301e\u301f\uff02\uff07"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain quote impersonator characters"
            )
        # An asterisk-shaped symbol impersonates
        # the glob wildcard in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above, including the fullwidth asterisk,
        # which is named here ahead of the
        # compatibility check so it gets the
        # asterisk verdict instead of the
        # separator one.
        if any(
            char in "\u204e\u2217\u2731\uff0a"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain asterisk impersonator characters"
            )
        # An equals-shaped symbol impersonates
        # the assignment separator in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            char in "\u2248\u2261\u2550"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain equals impersonator characters"
            )
        # A percent-shaped symbol impersonates
        # the format marker in capability listings
        # while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            char in "\u066a\u2030\u2031"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain percent impersonator characters"
            )
        # A caret-shaped symbol impersonates
        # the pattern anchor in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u02c4\u02c6\u2038\u2303"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain caret impersonator characters"
            )
        # An angle-shaped symbol impersonates
        # a redirection bracket in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u2039\u203a\u02c2\u02c3\u276e\u276f\u3008\u3009\u300a\u300b\u27e8\u27e9\u29fc\u29fd"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain angle impersonator characters"
            )
        # A semicolon-shaped symbol impersonates
        # the shell command separator in
        # capability listings while comparing as
        # a different capability, as with the
        # identity fields above.
        if any(
            char in "\u061b\u1364\u204f\u236e\u2e35"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain semicolon impersonator characters"
            )
        # A comma-shaped symbol impersonates
        # the list separator in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u060c\u066c\u2e41\u3001\u2e32\u2e34\uff64"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain comma impersonator characters"
            )
        # A question-shaped symbol impersonates
        # the glob wildcard in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u00bf\u061f\u2e2e\u203d"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain question mark impersonator characters"
            )
        # An exclamation-shaped symbol
        # impersonates the shell history
        # expansion mark in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u01c3\u1944\u2e51\u2e53\u00a1"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain exclamation impersonator characters"
            )
        # An ampersand-shaped symbol
        # impersonates the shell background
        # separator in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u214b\u204a"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain ampersand impersonator characters"
            )
        # A hash-shaped symbol impersonates
        # the comment marker in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u266f\u2317"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain hash impersonator characters"
            )
        # A parenthesis-shaped ornament
        # impersonates the shell grouping
        # character in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2768\u2769\u27ee\u27ef\u2985\u2986\u2e28\u2e29\uff08\uff09\uff5f\uff60"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain parenthesis impersonator characters"
            )
        # A bracket-shaped ornament
        # impersonates the shell grouping
        # character in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2772\u2773\u27e6\u27e7\u298b\u298c\u2e26\u2e27\u301a\u301b\uff3b\uff3d\u3010\u3011\u3014\u3015\u3016\u3017"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain bracket impersonator characters"
            )
        # A brace-shaped ornament
        # impersonates the shell expansion
        # character in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2774\u2775\u2983\u2984\uff5b\uff5d"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain brace impersonator characters"
            )
        # A plus-shaped symbol impersonates
        # the joining mark in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u2795\u271a\u271b\u229e"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain plus impersonator characters"
            )
        # A cross-shaped symbol impersonates
        # the letter x joining mark in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            char in "\u2715\u2716\u00d7\u2a2f\u2629\u271c"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain cross impersonator characters"
            )
        # A division-shaped symbol
        # impersonates the slash separator in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            char in "\u00f7\u27cc"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain division impersonator characters"
            )
        # A grave-shaped modifier
        # impersonates the shell
        # substitution backtick in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u02cb\u02ce\u02f4\u02f5\u2035"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain backtick impersonator characters"
            )
        # A bullet-shaped symbol
        # impersonates the dot separator
        # in capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u00b7\u2022\u2027\u22c5\u30fb"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain bullet impersonator characters"
            )
        # An ellipsis-shaped symbol
        # impersonates the repeated dot
        # separator in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2025\u2026\u22ef"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain ellipsis impersonator characters"
            )
        # A star-shaped symbol
        # impersonates the asterisk glob
        # wildcard in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2605\u2606\u2726\u2727\u2732\u2733\u2734\u2735"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain star impersonator characters"
            )
        # A check-shaped symbol impersonates
        # a passed or failed status marker
        # in capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2610\u2611\u2612\u2713\u2714\u2717\u2718"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain check impersonator characters"
            )
        # An arrow-shaped symbol impersonates
        # a flow or redirect marker in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2190\u2191\u2192\u2193\u21d0\u21d2"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain arrow impersonator characters"
            )
        # A geometric shape impersonates a
        # decorative badge in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char in "\u25a0\u25b2\u25cf\u25c6"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain geometric impersonator characters"
            )
        # A heart-shaped symbol impersonates
        # an endorsement marker in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u2661\u2665\u2764"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain heart impersonator characters"
            )
        # A fullwidth or small currency sign
        # impersonates the ASCII sign in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\uff04\ufe69\uffe0\uffe1\uffe5\u20a8"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain currency impersonator characters"
            )
        # A fullwidth or small at sign
        # impersonates the ASCII at sign in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\uff20\ufe6b"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain at sign impersonator characters"
            )
        # An enclosed letter or digit
        # impersonates the plain letter or
        # digit in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u2460" <= char <= "\u24ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosed impersonator characters"
            )
        # A fullwidth letter or digit
        # impersonates the ASCII letter or
        # digit in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\uff10" <= char <= "\uff19"
            or "\uff21" <= char <= "\uff3a"
            or "\uff41" <= char <= "\uff5a"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain fullwidth impersonator characters"
            )
        # A mathematical alphanumeric
        # letter or digit impersonates the
        # plain letter or digit in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001d400" <= char <= "\U0001d7ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain mathematical impersonator characters"
            )
        # A superscript or subscript
        # letter or digit impersonates the
        # plain letter or digit in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char in "\u00b9\u00b2\u00b3"
            or "\u2070" <= char <= "\u209f"
            or "\u1d2c" <= char <= "\u1d6a"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain superscript or subscript impersonator characters"
            )
        # A Roman numeral impersonates the
        # plain letters of the numeral in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u2160" <= char <= "\u2188"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain roman numeral impersonator characters"
            )
        # A vulgar fraction impersonates
        # the plain digit-and-slash
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u00bc" <= char <= "\u00be"
            or "\u2150" <= char <= "\u215e"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain fraction impersonator characters"
            )
        # A letterlike symbol impersonates
        # the plain letter spelling in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u2100" <= char <= "\u214f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain letterlike impersonator characters"
            )
        # A squared letter impersonates
        # the plain letter spelling in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001f130" <= char <= "\U0001f149"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain squared impersonator characters"
            )
        # An ordinal indicator reads as the plain
        # letter it resembles in listings yet
        # compares as a different identity, so it
        # impersonates the plain spelling the same
        # way a squared letter does, as the
        # accuracy labels already reject both.
        if any(
            char in "\u00aa\u00ba"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain ordinal indicator impersonator characters"
            )
        # A raised MC, MD or MR sign reads as the
        # plain letters in listings yet compares
        # as a different identity, so it
        # impersonates the plain spelling the same
        # way an ordinal indicator does; the
        # squared check above ends before them.
        if any(
            "\U0001f16a" <= char <= "\U0001f16c"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain raised sign impersonator characters"
            )
        # A negative circled letter impersonates
        # the plain letter spelling in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            "\U0001f150" <= char <= "\U0001f169"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain negative circled impersonator characters"
            )
        # A negative squared letter impersonates
        # the plain letter spelling in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            "\U0001f170" <= char <= "\U0001f189"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain negative squared impersonator characters"
            )
        # A dingbat circled digit impersonates
        # the plain digit spelling in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            "\u2776" <= char <= "\u2793"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain dingbat circled impersonator characters"
            )
        # A regional indicator letter impersonates
        # the plain letter spelling in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above.
        if any(
            "\U0001f1e6" <= char <= "\U0001f1ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain regional indicator impersonator characters"
            )
        # A combining enclosing mark wraps the
        # letter or digit before it in a circle,
        # square or keycap in capability listings,
        # as with the identity fields above. An
        # accent riding on a letter stays valid.
        if any(
            unicodedata.category(char) == "Me"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosing mark impersonator characters"
            )
        # A non-ASCII decimal digit impersonates
        # the plain digit spelling in capability
        # listings while comparing as a different
        # capability, as with the identity fields
        # above. The ASCII digits stay valid.
        if any(
            unicodedata.category(char) == "Nd"
            and char not in "0123456789"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain non-ASCII digit impersonator characters"
            )
        # A small-capital modifier letter
        # impersonates the plain capital
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u1d00" <= char <= "\u1d2b"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain small capital impersonator characters"
            )
        # A segmented digit impersonates the
        # plain digit spelling in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            "\U0001fbf0" <= char <= "\U0001fbf9"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain segmented digit impersonator characters"
            )
        # An enclosed supplement digit
        # impersonates the plain digit
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001f100" <= char <= "\U0001f10a"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosed supplement digit impersonator characters"
            )
        # A circled zero variant impersonates
        # the plain digit zero spelling in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            "\U0001f10b" <= char <= "\U0001f10d"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosed supplement zero impersonator characters"
            )
        # A phonetic extension letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u1d6b" <= char <= "\u1d7f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain phonetic extension impersonator characters"
            )
        # An enclosed supplement letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001f12a" <= char <= "\U0001f12e"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosed supplement letter impersonator characters"
            )
        # A phonetic extension supplement
        # letter impersonates the plain
        # letter spelling in capability
        # listings while comparing as a
        # different capability, as with
        # the identity fields above.
        if any(
            "\u1d80" <= char <= "\u1d9f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain phonetic extension supplement impersonator characters"
            )
        # A squared abbreviation impersonates
        # the plain letter spelling in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            "\U0001f14a" <= char <= "\U0001f14f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain squared abbreviation impersonator characters"
            )
        # A modifier letter supplement letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u1da0" <= char <= "\u1dbf"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain modifier letter supplement impersonator characters"
            )
        # A negative squared abbreviation
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001f18a" <= char <= "\U0001f18f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain negative squared abbreviation impersonator characters"
            )
        # A squared word impersonates the
        # plain letter spelling in
        # capability listings while
        # comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001f190" <= char <= "\U0001f1ac"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain squared word impersonator characters"
            )
        # A spacing modifier letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u02b0" <= char <= "\u02ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain spacing modifier impersonator characters"
            )
        # A modifier tone letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\ua700" <= char <= "\ua71f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain modifier tone impersonator characters"
            )
        # An IPA extension letter impersonates
        # the plain letter spelling in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            "\u0250" <= char <= "\u02af"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain IPA extension impersonator characters"
            )
        # A Latin ligature impersonates the
        # plain letter spelling in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            "\ufb00" <= char <= "\ufb06"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain ligature impersonator characters"
            )
        # An alphabetic presentation form
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\ufb13" <= char <= "\ufb4f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain presentation form impersonator characters"
            )
        # An Arabic presentation form
        # impersonates the plain Arabic
        # letter spelling in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            "\ufb50" <= char <= "\ufdff"
            or "\ufe70" <= char <= "\ufeff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain arabic presentation form impersonator characters"
            )
        # A Latin Extended-E small letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\uab30" <= char <= "\uab6f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-e impersonator characters"
            )
        # A Latin Extended-C letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u2c60" <= char <= "\u2c7f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-c impersonator characters"
            )
        # A Latin Extended-D letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\ua720" <= char <= "\ua7ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-d impersonator characters"
            )
        # A Latin Extended-F modifier letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U00010780" <= char <= "\U000107ba"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-f impersonator characters"
            )
        # A Latin Extended-G letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\U0001df00" <= char <= "\U0001dfff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-g impersonator characters"
            )
        # A Latin Extended-A letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u0100" <= char <= "\u017f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-a impersonator characters"
            )
        # A Latin Extended-B letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u0180" <= char <= "\u024f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended-b impersonator characters"
            )
        # A Latin Extended Additional letter
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u1e00" <= char <= "\u1eff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain latin extended additional impersonator characters"
            )
        # A squared Latin abbreviation
        # impersonates the plain letter
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\u3371" <= char <= "\u337a"
            or "\u3380" <= char <= "\u33df"
            or char == "\u33ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain squared latin abbreviation impersonator characters"
            )
        # A vertical presentation form
        # impersonates the separated
        # spelling in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            "\ufe10" <= char <= "\ufe19"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain vertical presentation form impersonator characters"
            )
        # An enclosed CJK character
        # impersonates the plain spelling in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            "\u3200" <= char <= "\u32ff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain enclosed CJK impersonator characters"
            )
        # A CJK vertical form impersonates
        # the separated spelling in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            "\ufe30" <= char <= "\ufe4f"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain CJK vertical form impersonator characters"
            )
        # A CJK radical supplement character
        # impersonates the ideograph spelling
        # in capability listings while
        # comparing as a different capability,
        # as with the identity fields above.
        if any(
            "\u2e80" <= char <= "\u2eff"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain CJK radical supplement impersonator characters"
            )
        # A Kangxi radical impersonates the
        # ideograph spelling in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            "\u2f00" <= char <= "\u2fdf"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain Kangxi radical impersonator characters"
            )
        # A halfwidth Katakana form
        # impersonates the Katakana spelling
        # in capability listings while
        # comparing as a different capability,
        # as with the identity fields above.
        if any(
            "\uff66" <= char <= "\uff9d"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain halfwidth Katakana impersonator characters"
            )
        # A small form variant impersonates
        # the plain punctuation spelling in
        # capability listings while comparing
        # as a different capability, as with
        # the identity fields above.
        if any(
            "\ufe50" <= char <= "\ufe6b"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain small form variant impersonator characters"
            )
        # A Cyrillic lookalike letter
        # impersonates the Latin letter or
        # digit it resembles in capability
        # listings while comparing as a
        # different capability, as with the
        # identity fields above.
        if any(
            char
            in "\u0405\u0406\u0408\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
            "\u0430\u0432\u0433\u0435\u0437\u043a\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0445"
            "\u0455\u0456\u0458\u04bb\u0501"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain Cyrillic lookalike impersonator characters"
            )
        # A Greek lookalike letter
        # impersonates the Latin letter it
        # resembles in capability listings
        # while comparing as a different
        # capability, as with the identity
        # fields above.
        if any(
            char
            in "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"
            "\u03b1\u03b3\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c0\u03c1\u03c4\u03c5\u03c7\u03c9"
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain Greek lookalike impersonator characters"
            )
        # A combining mark with no letter or
        # digit before it has nothing to combine
        # with in capability listings, as with
        # the identity fields above. A mark
        # riding on a letter stays valid.
        if any(
            unicodedata.category(char).startswith("M")
            and (index == 0 or capability[index - 1] in "-_ .")
            for capability in capabilities
            for index, char in enumerate(capability)
        ):
            raise ValueError(
                "Project capabilities must not contain orphan combining marks"
            )
        # A blank-rendering character shows as
        # nothing in capability listings yet
        # compares as a different capability, as
        # with the identity fields above, and a
        # filler letter alone names no capability
        # while passing the letter-or-digit check.
        if any(
            _is_blank_rendering(char)
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain blank-rendering characters"
            )
        # An unassigned or private-use character
        # has no agreed rendering in capability
        # listings, as with the identity fields
        # above.
        if any(
            unicodedata.category(char) in ("Cn", "Co")
            for capability in capabilities
            for char in capability
        ):
            raise ValueError(
                "Project capabilities must not contain unassigned or private-use characters"
            )
        # A compatibility character folds to a
        # separator or metacharacter wherever
        # capability names are normalised by
        # other tools, as with the identity
        # fields above.
        if any(
            unicodedata.normalize("NFKC", capability) != capability
            and any(
                char in unicodedata.normalize("NFKC", capability)
                for char in "/\\:*?[];|&$`<>(){}~#@+,%^=!\"'"
            )
            for capability in capabilities
        ):
            raise ValueError(
                "Project capabilities must not contain compatibility-folded separator characters"
            )
        # The repeat check folds compatibility
        # spellings too: a fullwidth spelling names
        # the same capability wherever other tools
        # normalise it, so it repeats the ASCII
        # spelling instead of naming a second
        # capability beside it.
        folded = [
            unicodedata.normalize("NFKC", capability).casefold()
            for capability in capabilities
        ]
        if len(set(folded)) != len(folded):
            raise ValueError("Project capabilities must not repeat")
        object.__setattr__(self, "capabilities", capabilities)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "capabilities": list(self.capabilities),
        }


DEFAULT_PROJECTS: tuple[ProjectSpec, ...] = (
    ProjectSpec(
        name="gravion-ai",
        role="core_ai",
        description="Modular local AI platform with specialist models and modules.",
        capabilities=("chat", "coder", "cyber", "support", "agentic", "website_builder"),
    ),
    ProjectSpec(
        name="rasgulla-ai",
        role="companion_ai",
        description="Local companion AI with intent routing, memory slots and eval-driven seed improvement.",
        capabilities=("companion_memory", "intent_routing", "hacker_help", "eval"),
    ),
    ProjectSpec(
        name="gravion-hacker",
        role="security_ai",
        description="Security assessment and reporting project used as the cyber capability reference.",
        capabilities=("security_assessment", "correlation", "reporting"),
    ),
    ProjectSpec(
        name="gravion-trainner",
        role="trainer",
        description="Evaluation, mistake-learning, experiment gating and parameter accounting for the Gravion projects.",
        capabilities=("evaluation", "mistake_learning", "experiment_gate", "parameter_accounting"),
    ),
)


def project_registry() -> list[dict[str, object]]:
    """Return the Gravion projects the trainer can evaluate and improve."""
    return [project.to_dict() for project in DEFAULT_PROJECTS]
