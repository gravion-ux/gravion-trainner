"""Private-data training demo: train on your own data, locally.

A company drops its own labelled documents into a folder on its own
machine. This module trains a Gravion sparse n-gram classifier on
that data entirely locally -- no network calls of any kind -- and
reports honest before/after accuracy on a leakage-clean holdout:
the "before" number is a majority-class baseline that has seen no
training data, the "after" number is the locally trained model on
holdout cases it never trained on.

Honest limits: this is a classifier over answer classes, not a
free-text language model. It routes/classifies company documents
(support tickets, enquiries, internal notes) into the labels the
company provides. It does not generate prose and it does not learn
facts beyond the labels in the supplied data.

Input formats (all local files):
- a folder of subfolders, one subfolder per label, containing
  .txt/.md documents;
- a .jsonl file with {"text": ..., "label": ...} per line;
- a .csv file with text,label columns.

By Priyanshu Kumar Thakur.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

# Unicode word characters (letters/digits in any script, e.g.
# Devanagari), so non-Latin company documents tokenise instead of
# silently producing an empty feature set.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
# Invisible format characters that copy-paste and word processors
# sprinkle inside words: zero-width space, soft hyphen, word
# joiner and a stray byte-order mark. They carry no meaning of
# their own, so they must not split one word into two unrelated
# features. Zero-width non-joiner/joiner are NOT removed: they
# change shaping and meaning in scripts such as Persian and
# Devanagari.
_INVISIBLE_JOINERS = str.maketrans("", "", "\u200b\u00ad\u2060\ufeff")
# Modifier-letter apostrophes: U+02BC (apostrophe), U+02B9
# (prime), U+02BB/U+02BD (turned/reversed comma, the okina).
# Unlike ASCII and curly apostrophes they are Unicode letters,
# so the token pattern kept "donʼt" as one token that matched
# nothing trained on "don't" (don + t). They are typed for the
# same apostrophe, so fold them to it. The half-rings U+02BE/
# U+02BF are NOT folded: they mark distinct consonants in
# transliteration, the way accents stay distinct.
_MODIFIER_APOSTROPHES = str.maketrans(
    "\u02bc\u02b9\u02bb\u02bd", "''''"
)
# Word separators inside a label: folder names use underscores,
# spreadsheets hyphens, prose spaces, for the same class. Word
# processors autocorrect the hyphen to a Unicode dash (U+2010
# hyphen, U+2011 non-breaking hyphen, U+2012 figure dash,
# U+2013 en dash, U+2014 em dash, U+2015 horizontal bar) and
# spreadsheets paste U+2212 minus for it; none of those is a
# different class from the ASCII hyphen. Dotted and slashed
# spellings ("customer.support" from a config key,
# "customer/support" from a path) are the same formatting
# choice again, so they fold too -- as do the colon of a
# namespaced key ("customer:support"), the pipe of a
# delimited export ("customer|support") and the backslash
# of a Windows path ("customer\support"), whose fullwidth
# forms NFKC already folds to those ASCII characters. The
# Unicode look-alikes of slash and dot are the same choice
# once more: fraction slash U+2044 and division slash
# U+2215 pasted for "/", middle dot U+00B7 and bullet
# U+2022 typed for "." in menus and lists. The list
# separators do the same: a semicolon-delimited export
# ("customer;support") and a comma list ("customer,support")
# are the same class again, their fullwidth and small forms
# folding to ";" and "," under NFKC. So do the remaining
# dot/bullet look-alikes typed in menus and lists: katakana
# middle dot U+30FB (its halfwidth form U+FF65 folds to it
# under NFKC), hyphenation point U+2027, triangular bullet
# U+2023 and hyphen bullet U+2043. The joiners of tags and
# team names do the same: the plus of a URL/tag spelling
# ("customer+support") and the ampersand of a prose team
# name ("customer&support"), whose fullwidth forms fold to
# "+" and "&" under NFKC. So do the at-sign of a handle
# ("customer@support") and the hash of a channel or tag
# ("customer#support"), fullwidth forms folding likewise.
# The remaining slash look-alikes pasted from maths and
# box-drawing text do the same: set minus U+2216, reverse
# solidus operator U+29F5, solidus with overbar U+29F6,
# reverse solidus with horizontal stroke U+29F7, big
# solidus U+29F8, big reverse solidus U+29F9 and the box
# diagonal U+2571. So do the remaining ASCII joiners of
# paths, tags and key spellings -- tilde, asterisk,
# equals, percent, dollar, exclamation, question mark
# and caret ("customer~support", "customer=support",
# "customer%support") -- whose fullwidth forms fold to
# them under NFKC; none of them names a different class
# from the space spelling, the way plus/ampersand and
# at-sign/hash did not. Quotes and brackets wrapping or
# joining a label do the same: ASCII apostrophe, quotation
# mark and grave accent, round/square/curly/angle brackets,
# the curly and low-9 quotation marks word processors
# substitute, single/double angle quotation marks and the
# prime (double prime folds to two primes under NFKC, and
# fullwidth brackets fold to their ASCII forms). So do the
# remaining look-alikes of already-folded joiners: rule-
# delayed U+29F4 and mathematical rising diagonal U+27CB
# for slash, caret insertion point U+2041 for caret, and
# triple plus U+29FB for plus. The operator spellings of
# the same joiners do the same: long division U+27CC for
# slash, double plus U+29FA for plus, asterism U+2042,
# asterisk operator U+2217 and star operator U+22C6 for
# asterisk, multiplication sign U+00D7 for the cross
# joiner, and the box diagonal U+2572 for backslash. So
# do the bar and tie look-alikes of pipe and underscore:
# broken bar U+00A6 (its fullwidth form U+FFE4 folds to
# it under NFKC), double vertical line U+2016 and light
# vertical bar U+2758 for pipe, and character tie U+2040,
# undertie U+203F and inverted undertie U+2054 for the
# underscore tie. So do the remaining division, multiply
# and dot operators -- division sign U+00F7 for slash,
# multiplication X U+2715 and heavy multiplication X
# U+2716 for the cross joiner, low asterisk U+204E for
# asterisk, and bullet operator U+2219 and dot operator
# U+22C5 for the middle dot -- and the typographic marks
# documents join headings with: dagger U+2020, double
# dagger U+2021, section sign U+00A7, pilcrow U+00B6,
# per mille U+2030 for percent, and reference mark
# U+203B. So do the currency and sign marks pasted from
# price and legal text -- cent U+00A2, pound U+00A3,
# currency sign U+00A4, yen U+00A5 and euro U+20AC for
# the dollar joiner, copyright U+00A9, registered
# U+00AE, degree U+00B0, and per ten thousand U+2031
# for percent -- and the math relation operators pasted
# from formulas: not equal U+2260, less/greater-or-equal
# U+2264/U+2265 and almost equal U+2248 for equals,
# infinity U+221E, square root U+221A, plus-minus
# U+00B1 and minus-or-plus U+2213 for plus, and tilde
# operator U+223C for tilde. So do the arrows pasted from
# flow and menu text -- left/up/right/down and left-right
# U+2190-U+2194, rightwards double U+21D2, long rightwards
# U+27F6, heavy wide-headed rightwards U+2794, and the
# black right-pointing triangle U+25B6 that stands in for
# one -- and the star, suit, shape and check marks pasted
# from rating and checklist text: black/white star
# U+2605/U+2606 for asterisk, heart/diamond/club/spade
# suits U+2665/U+2666/U+2663/U+2660, black square
# U+25A0 and black circle U+25CF for the bullet, and
# check/ballot marks U+2713/U+2714/U+2717/U+2718. So do
# the remaining arrows pasted from flow, trend and menu
# text -- up-down and the diagonals U+2195-U+2199, the
# left/up/down/left-right/up-down double arrows
# U+21D0/U+21D1/U+21D3-U+21D5, and the long leftwards and
# left-right arrows U+27F5/U+27F7 -- and the remaining
# geometric shapes pasted from checklist and rating text:
# white square U+25A1, black/white small square
# U+25AA/U+25AB, black/white up-pointing triangle
# U+25B2/U+25B3, black/white down-pointing triangle
# U+25BC/U+25BD, black/white left-pointing triangle
# U+25C0/U+25C1, black/white diamond U+25C6/U+25C7, and
# white circle U+25CB. So do the patterned squares and
# rectangles pasted from legend and status text -- white
# square with rounded corners, white square containing
# black small square and the filled squares
# U+25A2-U+25A9, white rectangle, black/white vertical
# rectangle and black/white parallelogram
# U+25AD-U+25B1 -- and the small triangles, pointers,
# diamonds and circles pasted from menu and rating text:
# black/white up-pointing small triangle U+25B4/U+25B5,
# black/white right-pointing small triangle
# U+25B8/U+25B9, white right-pointing pointer U+25BB,
# black/white down-pointing small triangle
# U+25BE/U+25BF, black/white left-pointing small
# triangle and pointer U+25C2-U+25C5, white diamond
# containing black small diamond, fisheye and lozenge
# U+25C8-U+25CA, and dotted circle, circle with vertical
# fill and bullseye U+25CC-U+25CE. So do the last
# rectangle/triangle/pointer leftovers and the half,
# inverse and quadrant circles pasted from status and
# progress text: black rectangle U+25AC, white
# right-pointing triangle U+25B7, black right-pointing
# pointer U+25BA, and circle with left/right/lower/upper
# half black, quadrant-black circles, half-black circles,
# inverse bullet/white circle, inverse half circles,
# quadrant arcs and half circles U+25D0-U+25E1. So do
# the corner triangles, white bullet, half/quadrant
# squares and circles, dotted/half triangles, large
# circle and medium squares pasted from legend and
# rating text U+25E2-U+25FF, completing the geometric
# shapes block. So do the miscellaneous symbols pasted
# from weather, status, chess, music and warning text
# U+2600-U+26FF, completing that block alongside the
# stars and suits already folded, and the dingbats
# pasted from checklist, rating and ornament text
# U+2700-U+27FF, completing that block alongside the
# check, multiplication, bar and arrow marks already
# folded. So do the braille patterns pasted from
# accessibility and pattern text U+2800-U+28FF, and
# the supplemental arrows pasted from diagram and
# technical text U+2900-U+29FF, completing that block
# alongside the slash and bracket marks already folded.
# So do the supplemental mathematical operators pasted
# from formula and technical text U+2A00-U+2AFF, and
# the miscellaneous symbols and arrows pasted from
# diagram, status and rating text U+2B00-U+2BFF. Two
# of the operators only reach the separator pattern
# through their NFKC expansions -- quadruple integral
# U+2A0C expands to four integral signs U+222B, and
# forking U+2ADC to nonforking plus combining long
# solidus overlay U+0338 -- so those expansion marks
# fold too, or the block would not fold whole. So do
# the supplemental punctuation pasted from editorial
# and transcription text U+2E00-U+2E7F. The CJK
# symbols and punctuation pasted from Japanese and
# Chinese text U+3000-U+303F fold selectively: only
# the true punctuation and symbol separators (the
# ideographic comma and full stop, ditto and postal
# marks, angle/corner/lenticular/tortoise-shell
# brackets, wave and wavy dashes, part alternation
# mark), never the letter-like iteration and closing
# marks, the Hangzhou numerals, or the tone marks,
# which stay part of the label. So do the Yijing
# hexagram symbols pasted from divination and calendar
# text U+4DC0-U+4DFF. The vertical presentation forms
# U+FE10-U+FE1F, CJK compatibility forms U+FE30-U+FE4F
# and small form variants U+FE50-U+FE6F pasted from
# vertical and legacy CJK text fold selectively too:
# most already reach the pattern through NFKC, but the
# sesame dots U+FE45/U+FE46 do not decompose and the
# overlines U+FE49-U+FE4C expand to space plus
# combining overline U+0305, so that expansion mark
# folds too. The combining half marks U+FE20-U+FE2F
# between those blocks and the variation selectors
# U+FE00-U+FE0F are not separators and stay. So do
# the Tai Xuan Jing symbols pasted from divination
# and calendar text U+1D300-U+1D356, the whole
# assigned block; the counting rod numerals and
# tally marks after them U+1D360-U+1D378 are
# numerals, not separators, and stay, as do the
# enclosed CJK and CJK compatibility forms
# U+3200-U+33FF, which expand through NFKC to the
# letters, ideographs, words and numbers they
# enclose. The musical symbols pasted from score
# and notation text U+1D100-U+1D1FF fold
# selectively: only the standalone symbols, plus
# the combining stem U+1D165 and flags
# U+1D16E-U+1D172 that the precomposed notes
# expand to through NFKC, or those notes would
# leave that mark behind. The remaining combining
# marks and the beam/tie/slur/phrase format
# controls are not separators and stay. So do the
# standalone ancient Greek musical notation symbols
# pasted from classical score text U+1D200-U+1D241
# and the leimma U+1D245; the combining triseme,
# tetraseme and pentaseme marks between them
# U+1D242-U+1D244 are not separators and stay. So do
# the mahjong tiles U+1F000-U+1F02B, domino tiles
# U+1F030-U+1F093 and playing cards
# U+1F0A0-U+1F0AE, U+1F0B1-U+1F0BF,
# U+1F0C1-U+1F0CF, U+1F0D1-U+1F0F5 pasted from
# game and score text -- all standalone symbols,
# none expanding through NFKC to letters or numbers,
# so the whole assigned set folds; the enclosed
# alphanumeric forms after them U+1F100-U+1F1FF,
# which expand to the digits and letters they
# enclose, stay part of the label. So do the
# miscellaneous symbols and pictographs pasted
# from chat and status text U+1F300-U+1F5FF --
# all standalone symbols, none expanding through
# NFKC to letters or numbers, so the whole block
# folds, skin-tone modifiers U+1F3FB-U+1F3FF
# included, or a modified pictograph would leave
# its modifier behind and still split the class;
# the enclosed ideographic forms before them
# U+1F200-U+1F2FF, which expand to the katakana
# and ideographs they enclose, stay part of the
# label. So do the emoticons U+1F600-U+1F64F,
# ornamental dingbats U+1F650-U+1F67F and
# transport and map symbols U+1F680-U+1F6FF
# pasted from the same chat and status text --
# likewise all standalone symbols with no NFKC
# expansion to letters or numbers. So do the
# alchemical symbols U+1F700-U+1F77F pasted from
# historical and esoteric text and the geometric
# shapes extended U+1F780-U+1F7FF pasted from
# chart and status text -- likewise all
# standalone symbols (124 and 103 assigned), none
# expanding through NFKC to letters or numbers,
# and no combining or format marks among them.
# So do the supplemental arrows-C U+1F800-U+1F8FF
# pasted from diagram and status text and the
# supplemental symbols-A U+1F900-U+1F9FF pasted
# from chat and status text -- likewise all
# standalone symbols (150 and 256 assigned), none
# expanding through NFKC to letters or numbers,
# and no combining or format marks among them.
# So do the supplemental symbols-B U+1FA00-U+1FAFF
# pasted from game, chat and status text -- all
# 205 assigned forms standalone symbols, none
# expanding through NFKC to letters or numbers,
# and no combining or format marks among them.
# The symbols for legacy computing pasted from
# terminal and retro-computing text fold
# selectively: the 202 assigned block, shade and
# chevron symbols U+1FB00-U+1FBCA, never the
# segmented digits U+1FBF0-U+1FBF9, which expand
# through NFKC to the digits they display. The
# enclosed alphanumeric and ideographic forms
# stay whole even where NFKC does not expand
# them: the negative circled and squared letters,
# squared words, regional indicator letters and
# rounded ideograph symbols still encode the
# letters, words and ideographs they enclose, so
# folding them would erase label text. So do the
# Byzantine musical symbols pasted from chant
# score text U+1D000-U+1D0F5 -- all 246 assigned
# forms standalone symbols, none expanding
# through NFKC to letters or numbers, and no
# combining or format marks among them. The
# Sutton SignWriting symbols pasted from sign
# notation text fold selectively: the 540
# standalone symbols and 5 punctuation marks,
# never the 127 combining head, fill and
# rotation modifiers, which are not separators
# and stay part of the label. So do the
# miscellaneous technical symbols pasted from
# keyboard, diagram and status text
# U+2300-U+23FF -- all 256 assigned forms
# standalone symbols, brackets and math
# symbols, none expanding through NFKC to
# letters or numbers (the angle brackets
# U+2329/U+232A already reached the pattern
# through their NFKC forms U+3008/U+3009), and
# no combining or format marks among them.
# The Znamenny musical notation symbols pasted
# from chant score text fold selectively: the
# 116 standalone neumes U+1CF50-U+1CFC3, never
# the 69 combining marks and modifiers before
# them, which are not separators and stay part
# of the label. So do the mathematical operators
# pasted from formula and technical text
# U+2200-U+22FF -- all 256 assigned forms math
# symbols, none expanding through NFKC to letters
# or numbers (the double and triple integrals
# expand to integral signs and the surface and
# volume integrals to contour integrals, all
# inside the block), and no combining or format
# marks among them. So do the box drawing
# symbols pasted from terminal, diagram and
# table text U+2500-U+257F -- all 128 assigned
# forms standalone symbols, none expanding
# through NFKC to letters or numbers, and no
# combining or format marks among them. So do
# the control pictures and optical character
# recognition symbols pasted from terminal,
# protocol and scan text U+2400-U+2426 and
# U+2440-U+244A -- all 50 assigned forms
# standalone symbols, none expanding through
# NFKC to letters or numbers, and no combining
# or format marks among them. So do the block
# elements pasted from terminal, chart and
# progress-bar text U+2580-U+259F -- all 32
# assigned forms standalone symbols, none
# expanding through NFKC to letters or numbers,
# and no combining or format marks among them.
# So do the arrows pasted from diagram, flow
# and navigation text U+2190-U+21FF -- all 112
# assigned forms standalone math and other
# symbols, none expanding through NFKC to
# letters or numbers, and no combining or
# format marks among them. The currency
# symbols pasted from price and invoice text
# fold selectively: 31 of the 32 assigned
# forms U+20A0-U+20BF, never the rupee sign
# U+20A8, which expands through NFKC to the
# letters it abbreviates and stays part of
# the label. So do the CJK strokes pasted
# from stroke-order and dictionary text
# U+31C0-U+31E3 -- all 36 assigned forms
# standalone symbols, none expanding through
# NFKC to letters or numbers, and no
# combining or format marks among them. So
# do the ideographic description characters
# pasted from character-composition text
# U+2FF0-U+2FFB -- all 12 assigned forms
# standalone symbols, none expanding through
# NFKC to letters or numbers, and no
# combining or format marks among them. So
# do the Yi radicals pasted from Yi
# dictionary and index text U+A490-U+A4C6
# -- all 55 assigned forms standalone
# symbols, none expanding through NFKC to
# letters or numbers, and no combining or
# format marks among them. The CJK radicals
# supplement pasted from dictionary and
# index text folds selectively: 113 of the
# 115 assigned forms U+2E80-U+2E99 and
# U+2E9B-U+2EF3, never the mother radical
# U+2E9F or the simplified turtle radical
# U+2EF3, which expand through NFKC to the
# ideographs they stand for and stay part
# of the label. The Phaistos Disc signs
# pasted from inscription and catalogue
# text fold selectively: the 45 standalone
# signs U+101D0-U+101FC, never the
# combining oblique stroke U+101FD after
# them, which is not a separator and stays
# part of the label; none expands through
# NFKC to letters or numbers. So do the
# modifier tone letters pasted from
# phonetic and dictionary text
# U+A700-U+A716 -- all 23 assigned forms
# standalone modifier symbols, none
# expanding through NFKC to letters or
# numbers, and no combining or format
# marks among them; the modifier letters
# after them are letters and stay. So do
# the ancient symbols pasted from
# inscription and catalogue text
# U+10190-U+1019C and U+101A0 -- all 14
# assigned forms standalone symbols, none
# expanding through NFKC to letters or
# numbers, and no combining or format
# marks among them. The Aegean separators,
# check mark and weight and measure signs
# pasted from inscription and catalogue
# text fold selectively: the 12 assigned
# forms U+10100-U+10102 and
# U+10137-U+1013F, never the Aegean
# numbers between them, which are numbers
# and stay part of the label; none of the
# 12 expands through NFKC to letters or
# numbers. The ancient Greek number-block
# symbols pasted from inscription and
# catalogue text fold selectively: the 20
# standalone symbols U+10179-U+10189 and
# U+1018C-U+1018E, never the acrophonic
# and fraction number forms around them,
# which are numbers and stay part of the
# label; none of the 20 expands through
# NFKC to letters or numbers, and no
# combining or format marks sit among
# them. So do the Ethiopic punctuation
# marks pasted from Ethiopic text
# U+1360-U+1368 -- all 9 assigned forms
# standalone punctuation, none expanding
# through NFKC to letters or numbers;
# the Ethiopic letters, digits and
# combining marks around them stay. So
# do the Siddham punctuation marks
# pasted from Siddham text
# U+115C1-U+115D7 -- all 23 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Siddham letters and
# combining marks around them stay. So
# do the Samaritan punctuation marks
# pasted from Samaritan text
# U+0830-U+083E -- all 15 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Samaritan letters and
# combining marks around them stay. So
# do the Syriac punctuation marks
# pasted from Syriac text
# U+0700-U+070D -- all 14 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Syriac letters,
# combining marks and abbreviation
# mark around them stay. So do the
# NKo punctuation marks pasted from
# NKo text U+07F7-U+07F9 -- all 3
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the NKo
# letters, digits and combining marks
# around them stay. So do the Armenian
# punctuation marks pasted from
# Armenian text U+055A-U+055F and
# U+0589-U+058A -- all 8 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Armenian letters and
# modifier letter around them stay. So
# do the Hebrew punctuation marks
# pasted from Hebrew text
# U+05F3-U+05F4 -- both assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Hebrew letters,
# combining marks and ligatures around
# them stay. So do the Tibetan
# punctuation marks pasted from
# Tibetan text U+0F04-U+0F12 and
# U+0F14 -- all 16 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Tibetan letters,
# combining marks, digits and symbols
# around them stay. So do the
# Mongolian punctuation marks pasted
# from Mongolian text U+1800-U+180A
# -- all 11 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Mongolian letters, digits and
# combining marks around them stay. So
# do the remaining Tibetan punctuation
# marks pasted from Tibetan text
# U+0F3A-U+0F3D, U+0F85, U+0FD0-U+0FD4
# and U+0FD9-U+0FDA -- all 12 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Tibetan letters,
# combining marks, digits and symbols
# around them stay. So do the Khmer
# punctuation marks pasted from Khmer
# text U+17D4-U+17D6 and U+17D8-U+17DA
# -- all 6 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the Khmer
# letters, combining marks, digits,
# modifier letter and currency symbol
# around them stay. So do the Myanmar
# punctuation marks pasted from Myanmar
# text U+104A-U+104F -- all 6 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Myanmar letters,
# combining marks, digits and symbols
# around them stay. So do the
# Philippine punctuation marks pasted
# from Philippine text U+1735-U+1736
# -- both assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Philippine letters and combining
# marks around them stay. So do the
# Thai punctuation marks pasted from
# Thai text U+0E4F and U+0E5A-U+0E5B
# -- all 3 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the Thai
# letters, combining marks, digits and
# currency symbol around them stay. So
# do the Balinese punctuation marks
# pasted from Balinese text
# U+1B5E-U+1B60 -- all 3 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Balinese letters,
# combining marks, digits and musical
# symbols around them stay. So do the
# remaining Balinese punctuation marks
# pasted from Balinese text
# U+1B5A-U+1B5D and U+1B7D-U+1B7E --
# all 6 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Balinese letters, combining marks,
# digits and musical symbols around
# them stay. So do the Buginese and
# Limbu punctuation marks pasted from
# Buginese and Limbu text U+1A1E-U+1A1F
# and U+1944-U+1945 -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Buginese and Limbu
# letters and combining marks, and the
# Limbu digits and symbol, around them
# stay. So do the Batak punctuation
# marks pasted from Batak text
# U+1BFC-U+1BFF -- all 4 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Batak letters and
# combining marks around them stay. So
# do the Lepcha punctuation marks
# pasted from Lepcha text
# U+1C3B-U+1C3F -- all 5 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Lepcha letters,
# combining marks and digits around
# them stay. So do the Ol Chiki
# punctuation marks pasted from
# Ol Chiki text U+1C7E-U+1C7F -- both
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Ol Chiki letters and digits around
# them stay. So do the Cham
# punctuation marks pasted from Cham
# text U+AA5C-U+AA5F -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Cham letters, combining
# marks and digits around them stay.
# So do the Kayah Li punctuation marks
# pasted from Kayah Li text
# U+A92E-U+A92F -- both assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Kayah Li letters,
# combining marks and digits around
# them stay. So do the Javanese
# punctuation marks pasted from
# Javanese text U+A9C1-U+A9CD and
# U+A9DE-U+A9DF -- all 15 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Javanese letters,
# combining marks and digits around
# them stay. So does the Rejang
# section mark pasted from Rejang
# text U+A95F -- the 1 assigned form
# standalone punctuation, not
# expanding through NFKC to letters
# or numbers; the Rejang letters and
# combining marks around it stay.
# So do the Tai Viet punctuation
# marks pasted from Tai Viet text
# U+AADE-U+AADF -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Tai Viet letters,
# combining marks and modifier
# letter around them stay. So do the
# Meetei Mayek punctuation marks
# pasted from Meetei Mayek text
# U+ABEB and U+AAF0-U+AAF1 -- all 3
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Meetei Mayek letters, combining
# marks, digits and modifier letters
# around them stay. So do the
# Phags-Pa punctuation marks pasted
# from Phags-Pa text U+A874-U+A877 --
# all 4 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Phags-Pa letters around them stay.
# So do the Saurashtra punctuation
# marks pasted from Saurashtra text
# U+A8CE-U+A8CF -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Saurashtra letters,
# combining marks and digits around
# them stay. So do the Tai Tham
# punctuation marks pasted from Tai
# Tham text U+1AA0-U+1AA6 and
# U+1AA8-U+1AAD -- all 13 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Tai Tham letters,
# combining marks, digits and modifier
# letter U+1AA7 around them stay.
# So do the Sundanese Supplement
# punctuation marks pasted from
# Sundanese text U+1CC0-U+1CC7 -- all
# 8 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Sundanese letters, combining marks
# and digits around them stay. So does
# the Vedic Extensions punctuation mark
# pasted from Vedic text U+1CD3 -- the
# 1 assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the Vedic
# letters and combining marks around
# it stay. So do the Mongolian
# Supplement punctuation marks pasted
# from Mongolian text
# U+11660-U+1166C -- all 13 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Mongolian letters,
# combining marks and digits around
# them stay. So do the Kawi
# punctuation marks pasted from Kawi
# text U+11F43-U+11F4F -- all 13
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the Kawi
# letters, combining marks and digits
# around them stay. So does the Tamil Supplement
# punctuation mark pasted from Tamil
# text U+11FFF -- the 1 assigned form
# standalone punctuation, not expanding
# through NFKC to letters or numbers;
# the Tamil fractions, currency signs,
# other signs, letters and digits
# around it stay. So do the Cuneiform punctuation
# marks pasted from Cuneiform text
# U+12470-U+12474 -- all 5 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Cuneiform numeric signs
# and syllabic signs around them stay. So do the Cypro-Minoan punctuation
# marks pasted from Cypro-Minoan text
# U+12FF1-U+12FF2 -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Cypro-Minoan sign
# U+12FF0 around them stays. So do the Mro punctuation marks
# pasted from Mro text
# U+16A6E-U+16A6F -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Mro letters and digits
# around them stay. So do the Makasar punctuation marks
# pasted from Makasar text
# U+11EF7-U+11EF8 -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Makasar letters and
# combining marks around them stay. So do the Medefaidrin punctuation
# marks pasted from Medefaidrin text
# U+16E97-U+16E9A -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Medefaidrin letters and
# digits around them stay. So do the Adlam punctuation marks
# pasted from Adlam text
# U+1E95E-U+1E95F -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Adlam letters, combining
# marks and digits around them stay. So does the Duployan punctuation
# mark pasted from Duployan text
# U+1BC9F -- the 1 assigned form
# standalone punctuation, not expanding
# through NFKC to letters or numbers;
# the Duployan letters, combining marks
# and sign around it stay. So does the Bassa Vah punctuation
# mark pasted from Bassa Vah text
# U+16AF5 -- the 1 assigned form
# standalone punctuation, not
# expanding through NFKC to letters
# or numbers; the Bassa Vah letters
# and combining marks around it
# stay. So do the Pahawh Hmong
# punctuation marks pasted from
# Pahawh Hmong text U+16B37-U+16B3B
# and U+16B44 -- all 6 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Pahawh Hmong
# letters, combining marks, modifier
# letters, signs and digits around
# them stay. So does the Ugaritic
# punctuation mark pasted from
# Ugaritic text U+1039F -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Ugaritic letters around it stay.
# So does the Old Persian
# punctuation mark pasted from Old
# Persian text U+103D0 -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Old Persian signs and number signs
# around it stay. So does the
# Caucasian Albanian punctuation
# mark pasted from Caucasian
# Albanian text U+1056F -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Caucasian Albanian letters around
# it stay. So does the Imperial
# Aramaic punctuation mark pasted
# from Imperial Aramaic text U+10857
# -- the 1 assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Imperial Aramaic letters and
# numbers around it stay. So does
# the Phoenician punctuation mark
# pasted from Phoenician text
# U+1091F -- the 1 assigned form
# standalone punctuation, not
# expanding through NFKC to letters
# or numbers; the Phoenician letters
# and numbers around it stay. So
# does the Lydian punctuation mark
# pasted from Lydian text U+1093F --
# the 1 assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Lydian letters around it stay. So
# do the Kharoshthi punctuation
# marks pasted from Kharoshthi text
# U+10A50-U+10A58 -- all 9 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Kharoshthi
# letters, combining marks and
# digits around them stay. So do
# the Manichaean punctuation marks
# pasted from Manichaean text
# U+10AF0-U+10AF6 -- all 7 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Manichaean
# letters, sign, combining marks and
# numbers around them stay. So
# does the Old South Arabian
# punctuation mark pasted from Old
# South Arabian text U+10A7F -- the
# 1 assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Old South Arabian letters and
# numbers around it stay. So do
# the Avestan punctuation marks
# pasted from Avestan text
# U+10B39-U+10B3F -- all 7 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Avestan letters
# around them stay. So do
# the Psalter Pahlavi punctuation
# marks pasted from Psalter Pahlavi
# text U+10B99-U+10B9C -- all 4
# assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Psalter Pahlavi
# letters and numbers around them
# stay. So does the Yezidi
# punctuation mark pasted from
# Yezidi text U+10EAD -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Yezidi letters and combining
# marks around it stay. So do
# the Sogdian punctuation marks
# pasted from Sogdian text
# U+10F55-U+10F59 -- all 5
# assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Sogdian letters,
# combining marks and numbers
# around them stay. So do the
# Old Uyghur punctuation marks
# pasted from Old Uyghur text
# U+10F86-U+10F89 -- all 4
# assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Old Uyghur letters
# and combining marks around them
# stay. So do the Brahmi
# punctuation marks pasted from
# Brahmi text U+11047-U+1104D --
# all 7 assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Brahmi letters,
# combining marks and numbers
# around them stay. So do the
# Kaithi punctuation marks pasted
# from Kaithi text U+110BB-U+110BC
# and U+110BE-U+110C1 -- all 6
# assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Kaithi letters,
# combining marks and number sign
# around them stay. So do the
# Chakma punctuation marks pasted
# from Chakma text U+11140-U+11143
# -- all 4 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Chakma letters,
# combining marks and digits around
# them stay. So do the Mahajani
# punctuation marks pasted from
# Mahajani text U+11174-U+11175 --
# both assigned forms standalone
# punctuation, neither expanding
# through NFKC to letters or
# numbers; the Mahajani letters and
# combining marks around them stay.
# So do the Sharada punctuation
# marks pasted from Sharada text
# U+111C5-U+111C8, U+111CD, U+111DB
# and U+111DD-U+111DF -- all 9
# assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Sharada letters,
# combining marks and digits around
# them stay. So do the Khojki
# punctuation marks pasted from
# Khojki text U+11238-U+1123D --
# all 6 assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Khojki letters and
# combining marks around them stay.
# So does the Multani punctuation
# mark pasted from Multani text
# U+112A9 -- the 1 assigned form
# standalone punctuation, not
# expanding through NFKC to letters
# or numbers; the Multani letters
# around it stay. So do the Newa
# punctuation marks pasted from
# Newa text U+1144B-U+1144F,
# U+1145A-U+1145B and U+1145D --
# all 8 assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Newa letters,
# combining marks and digits around
# them stay. So does the Tirhuta
# punctuation mark pasted from
# Tirhuta text U+114C6 -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Tirhuta letters, combining marks
# and digits around it stay. So do
# the Modi punctuation marks pasted
# from Modi text U+11641-U+11643 --
# all 3 assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Modi letters,
# combining marks and digits around
# them stay. So does the Takri
# punctuation mark pasted from
# Takri text U+116B9 -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Takri letters, combining marks
# and digits around it stay. So do
# the Ahom punctuation marks pasted
# from Ahom text U+1173C-U+1173E --
# all 3 assigned forms standalone
# punctuation, none expanding
# through NFKC to letters or
# numbers; the Ahom letters,
# combining marks, digits and
# numbers around them stay. So does
# the Dogra punctuation mark pasted
# from Dogra text U+1183B -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# Dogra letters and combining marks
# around it stay. So do the Dives
# Akuru punctuation marks pasted
# from Dives Akuru text
# U+11944-U+11946 -- all 3 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Dives Akuru
# letters, combining marks and
# digits around them stay. So does
# the Nandinagari punctuation mark
# pasted from Nandinagari text
# U+119E2 -- the 1 assigned form
# standalone punctuation, not
# expanding through NFKC to letters
# or numbers; the Nandinagari
# letters and combining marks
# around it stay. So do the
# Zanabazar punctuation marks
# pasted from Zanabazar text
# U+11A3F-U+11A46 -- all 8 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Zanabazar letters
# and combining marks around them
# stay. So do the Soyombo
# punctuation marks pasted from
# Soyombo text U+11A9A-U+11A9C and
# U+11A9E-U+11AA2 -- all 8 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Soyombo letters
# (including the pluta U+11A9D
# between them) and combining marks
# around them stay. So do the
# Devanagari Extended-A punctuation
# marks pasted from Devanagari text
# U+11B00-U+11B09 -- all 10 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Devanagari letters
# and combining marks around them
# stay. So do the Bhaiksuki
# punctuation marks pasted from
# Bhaiksuki text U+11C41-U+11C45 --
# all 5 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Bhaiksuki letters, combining marks
# and digits around them stay. So do
# the Marchen punctuation marks
# pasted from Marchen text
# U+11C70-U+11C71 -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Marchen letters
# and combining marks around them
# stay. So does the Old Chinese
# punctuation mark pasted from Old
# Chinese text U+16FE2 -- the 1
# assigned form standalone
# punctuation, not expanding through
# NFKC to letters or numbers; the
# iteration and combining marks
# around it stay. So do the inverted
# punctuation marks pasted from
# Spanish text U+00A1 and U+00BF --
# both assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# ordinal indicators, superscript
# numbers and micro sign around them
# stay. So do the Hebrew maqaf and
# paseq punctuation marks pasted from
# Hebrew text U+05BE and U+05C0 --
# both assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Hebrew points and letters around
# them stay. So do the Hebrew sof
# pasuq and nun hafukha punctuation
# marks pasted from Hebrew text
# U+05C3 and U+05C6 -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Hebrew points and
# marks around them stay. So do the
# Arabic per mille, per ten
# thousand, comma and
# date separator punctuation marks
# pasted from Arabic text U+0609,
# U+060A, U+060C and U+060D -- all 4
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Arabic math, currency and verse
# signs around them stay. So do the
# Arabic semicolon, end of text,
# triple dot and question punctuation
# marks pasted from Arabic text
# U+061B, U+061D, U+061E and U+061F
# -- all 4 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Arabic combining marks, letter mark
# and letters around them stay. So do
# the Arabic percent, decimal
# separator, thousands separator, five
# pointed star and full stop
# punctuation marks pasted from Arabic
# text U+066A, U+066B, U+066C, U+066D
# and U+06D4 -- all 5 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Arabic digits and
# letters around them stay. So do the
# Mandaic punctuation and Devanagari
# danda, double danda and abbreviation
# sign punctuation marks pasted from
# Mandaic and Devanagari text U+085E,
# U+0964, U+0965 and U+0970 -- all 4
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Mandaic and Devanagari marks, digits
# and letters around them stay. So do
# the Bengali, Gurmukhi and Gujarati
# abbreviation sign punctuation marks
# pasted from Bengali, Gurmukhi and
# Gujarati text U+09FD, U+0A76 and
# U+0AF0 -- all 3 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters
# or numbers; the Bengali, Gurmukhi
# and Gujarati letters, marks, digits
# and currency sign around them stay.
# So do the Telugu and Kannada siddham,
# Sinhala kunddaliya and Georgian
# paragraph separator punctuation
# marks pasted from Telugu, Kannada,
# Sinhala and Georgian text U+0C77,
# U+0C84, U+0DF4 and U+10FB -- all 4
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Telugu, Kannada, Sinhala and
# Georgian letters, marks and
# fraction digits around them stay.
# So do the Canadian syllabics hyphen
# and full stop, Ogham feather and
# reversed feather, and Runic single,
# multiple and cross punctuation
# marks pasted from Canadian
# syllabics, Ogham and Runic text
# U+1400, U+166E, U+169B, U+169C,
# U+16EB, U+16EC and U+16ED -- all 7
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Canadian syllabics, Ogham and Runic
# letters, signs and number around
# them stay. So do the double low
# line and reversed prime punctuation
# marks U+2017 and U+2035 -- both
# assigned forms standalone
# punctuation, neither expanding
# through NFKC to letters or numbers
# (U+2017 expands only to a space and
# the combining double low line
# U+0333, which folds with it, and
# the reversed double and triple
# primes expand only to U+2035);
# the caret and combining marks
# around them stay. So do the caret
# and interrobang punctuation marks
# U+2038 and U+203D -- both assigned
# forms standalone punctuation,
# neither expanding through NFKC to
# letters or numbers; the reversed
# semicolon, modifier letter and
# combining marks around them stay.
# So do the left and right square
# bracket with quill, Tironian sign
# et, reversed pilcrow sign and black
# leftwards and rightwards bullet
# punctuation marks U+2045, U+2046,
# U+204A, U+204B, U+204C and U+204D
# -- all 6 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# reversed semicolon, close up, two
# asterisks aligned vertically and
# swung dash punctuation marks around
# them stay. So do the reversed
# semicolon, close up and two
# asterisks aligned vertically
# punctuation marks U+204F, U+2050 and
# U+2051 -- all 3 assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the commercial minus sign
# and swung dash punctuation marks
# around them stay. So do the swung
# dash, flower punctuation mark and
# three dot punctuation marks U+2053,
# U+2055 and U+2056 -- all 3 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the commercial minus sign
# and four dot punctuation marks
# around them stay. So do the four,
# five and two dot punctuation marks
# U+2058, U+2059 and U+205A -- all 3
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# commercial minus sign and four dot
# mark punctuation marks around them
# stay. So do the four dot mark,
# dotted cross, tricolon and vertical
# four dots punctuation marks U+205B,
# U+205C, U+205D and U+205E -- all 4
# assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# commercial minus sign and Coptic
# punctuation marks around them stay.
# So do the Coptic old Nubian full
# stop, direct question mark, indirect
# question mark and verse divider
# punctuation marks U+2CF9, U+2CFA,
# U+2CFB and U+2CFC -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Coptic fraction one
# half and Coptic full stop and
# morphological divider punctuation
# marks around them stay. So do the
# Coptic full stop, Coptic
# morphological divider, Tifinagh
# separator mark and katakana-hiragana
# double hyphen punctuation marks
# U+2CFE, U+2CFF, U+2D70 and U+30A0 --
# all 4 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Coptic fraction one half and Lisu
# punctuation marks around them stay.
# So do the Lisu punctuation comma and
# Lisu punctuation full stop marks
# U+A4FE and U+A4FF -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Slavonic asterisk,
# Cyrillic kavyka and Bamum
# punctuation marks around them stay.
# So do the Vai comma, Vai full stop
# and Vai question mark punctuation
# marks U+A60D, U+A60E and U+A60F --
# all 3 assigned forms standalone
# punctuation, none expanding through
# NFKC to letters or numbers; the
# Slavonic asterisk, Cyrillic kavyka
# and Bamum punctuation marks around
# them stay.
# So do the Slavonic asterisk and
# Cyrillic kavyka punctuation marks
# U+A673 and U+A67E -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Bamum semicolon, Bamum
# question mark and Devanagari
# punctuation marks around them stay.
# So do the Bamum njaemli, Bamum full
# stop, Bamum colon and Bamum comma
# punctuation marks U+A6F2, U+A6F3,
# U+A6F4 and U+A6F5 -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Bamum semicolon, Bamum
# question mark and Devanagari
# punctuation marks around them stay.
# So do the Bamum semicolon and Bamum
# question mark punctuation marks
# U+A6F6 and U+A6F7 -- both assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the ornate left and right
# parenthesis punctuation marks around
# them stay.
# So do the Devanagari sign pushpika,
# Devanagari gap filler, Devanagari
# caret and Devanagari sign siddham
# punctuation marks U+A8F8, U+A8F9,
# U+A8FA and U+A8FC -- all 4 assigned
# forms standalone punctuation, none
# expanding through NFKC to letters or
# numbers; the Devanagari headstroke
# and Jain om letters and the ornate
# parenthesis punctuation marks around
# them stay.
# So do the ornate left parenthesis
# and ornate right parenthesis
# punctuation marks U+FD3E and
# U+FD3F -- both assigned forms
# standalone punctuation, none
# expanding through NFKC to letters or
# numbers; they are the last unfolded
# punctuation marks, and the commercial
# minus sign and Coptic fraction one
# half around them stay.
# So do the remaining currency symbols
# that do not expand through NFKC to
# letters: U+058F, U+060B, U+07FE,
# U+07FF, U+09F2, U+09F3, U+09FB,
# U+0AF1, U+0BF9, U+0E3F, U+17DB,
# U+20C0, U+A838, U+11FDD-U+11FE0,
# U+1E2FF and U+1ECB0 -- all 19
# assigned forms standalone currency
# symbols, matching the currency signs
# already folded; the rupee sign
# U+20A8 and rial sign U+FDFC stay,
# because they expand through NFKC to
# the letters they abbreviate.
# So do the Cyrillic thousands sign
# and the right-facing and left-facing
# Armenian eternity signs U+0482,
# U+058D and U+058E -- all 3 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Arabic other symbols
# around them stay.
# So do the Arabic poetic verse sign,
# Arabic sign misra, Arabic start of
# rub el hizb, Arabic place of sajdah,
# Arabic sign Sindhi ampersand and
# Arabic sign Sindhi postposition men
# other symbols U+060E, U+060F, U+06DE,
# U+06E9, U+06FD and U+06FE -- all 6
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the Nko and
# Bengali other symbols around them
# stay.
# So do the Nko symbol oo dennen,
# Bengali isshar and Oriya isshar
# other symbols U+07F6, U+09FA and
# U+0B70 -- all 3 assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Tamil other symbols
# around them stay.
# So do the Tamil day, month, year,
# debit, credit, as above and number
# sign other symbols U+0BF3, U+0BF4,
# U+0BF5, U+0BF6, U+0BF7, U+0BF8 and
# U+0BFA -- all 7 assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Telugu and Malayalam
# other symbols around them stay.
# So do the Telugu sign tuumu,
# Malayalam sign para and Malayalam
# date mark other symbols U+0C7F,
# U+0D4F and U+0D79 -- all 3 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Tibetan other symbols
# around them stay.
# So do the Tibetan mark gter yig mgo
# truncated a, Tibetan mark gter yig
# mgo -um rnam bcad ma and Tibetan
# mark gter yig mgo -um gter tsheg ma
# other symbols U+0F01, U+0F02 and
# U+0F03 -- all 3 assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining Tibetan other
# symbols around them stay.
# So do the Tibetan mark caret -dzud
# rtags me long can, Tibetan logotype
# sign chad rtags, Tibetan logotype
# sign lhag rtags and Tibetan
# astrological sign sgra gcan -char
# rtags other symbols U+0F13, U+0F15,
# U+0F16 and U+0F17 -- all 4 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining Tibetan other
# symbols around them stay.
# So do the Tibetan sign rdel dkar
# gcig, rdel dkar gnyis, rdel dkar
# gsum, rdel nag gcig, rdel nag gnyis
# and rdel dkar rdel nag other
# symbols U+0F1A, U+0F1B, U+0F1C,
# U+0F1D, U+0F1E and U+0F1F -- all 6
# assigned forms standalone other
# symbols, none expanding through
# NFKC to letters or numbers; the
# remaining Tibetan other symbols
# around them stay.
# So do the Tibetan mark bsdus rtags,
# Tibetan mark caret -dzud rtags bzhi
# mig can and Tibetan mark che mgo
# other symbols U+0F34, U+0F36 and
# U+0F38 -- all 3 assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining Tibetan other
# symbols around them stay.
# So do the Tibetan ku ru kha and
# Tibetan ku ru kha bzhi mig can
# other symbols U+0FBE and U+0FBF --
# both assigned forms standalone other
# symbols, none expanding through
# NFKC to letters or numbers; the
# remaining Tibetan other symbols
# around them stay.
# So do the Tibetan cantillation sign
# heavy beat, light beat, cang te-u and
# sbub -chal and Tibetan symbol dril
# bu and rdo rje other symbols
# U+0FC0, U+0FC1, U+0FC2, U+0FC3,
# U+0FC4 and U+0FC5 -- all 6 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Tibetan symbol padma
# gdan combining mark U+0FC6 and the
# remaining Tibetan other symbols
# around them stay.
# So do the Tibetan symbol rdo rje
# rgya gram, phur pa, nor bu, nor bu
# nyis -khyil, nor bu gsum -khyil and
# nor bu bzhi -khyil other symbols
# U+0FC7, U+0FC8, U+0FC9, U+0FCA,
# U+0FCB and U+0FCC -- all 6 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining Tibetan other
# symbols around them stay.
# So do the Tibetan sign rdel nag rdel
# dkar and Tibetan sign rdel nag gsum
# other symbols U+0FCE and U+0FCF --
# both assigned forms standalone other
# symbols, none expanding through
# NFKC to letters or numbers; the
# remaining other symbols around them
# stay.
# So do the right-facing svasti sign,
# left-facing svasti sign,
# right-facing svasti sign with dots
# and left-facing svasti sign with
# dots other symbols U+0FD5, U+0FD6,
# U+0FD7 and U+0FD8 -- all 4 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Myanmar symbol shan one
# and Myanmar symbol shan exclamation
# other symbols U+109E and U+109F --
# both assigned forms standalone other
# symbols, none expanding through
# NFKC to letters or numbers; the
# remaining other symbols around them
# stay.
# So do the Ethiopic tonal mark yizet,
# deret, rikrik, short rikrik, difat,
# kenat, chiret, hidet, deret-hidet
# and kurt other symbols U+1390,
# U+1391, U+1392, U+1393, U+1394,
# U+1395, U+1396, U+1397, U+1398 and
# U+1399 -- all 10 assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Canadian syllabics chi sign
# and Limbu sign loo other symbols
# U+166D and U+1940 -- both assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the New Tai Lue sign lae and
# New Tai Lue sign laev other symbols
# U+19DE and U+19DF -- both assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Khmer symbol pathamasat and
# Khmer symbol koet other symbols
# U+19E0-U+19EF -- all 16 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Khmer symbol tuteyasat and
# Khmer symbol roc other symbols
# U+19F0-U+19FF -- all 16 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Balinese musical symbol
# dong through dang gede other symbols
# U+1B61-U+1B6A -- all 10 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the remaining other symbols
# around them stay.
# So do the Balinese musical symbol
# right-hand and left-hand other
# symbols U+1B74-U+1B7C -- all 9
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the remaining
# other symbols around them stay.
# So do the letterlike centre-line
# ounce other symbols U+2104, U+2108,
# U+2114, U+2117, U+211E, U+211F, U+2123
# and U+2125 -- all 8
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the NFKC-
# expanding letterlike forms and the
# remaining other symbols around them
# stay.
# So do the letterlike inverted-ohm
# samaritan-source other symbols
# U+2127, U+2129, U+212E, U+213A, U+214A,
# U+214C, U+214D and U+214F -- all 8
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the NFKC-
# expanding letterlike forms and the
# remaining other symbols around them
# stay.
# So do the turned digit other symbols
# U+218A and U+218B -- both assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the parenthesized and
# circled letter other symbols and the
# remaining other symbols around them
# stay.
# So do the Coptic symbol mi ro through
# shima sima other symbols
# U+2CE5-U+2CEA -- all 6 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the CJK and Kangxi radical
# other symbols and the remaining
# other symbols around them stay.
# So do the ideographic annotation
# linking mark and reverse mark other
# symbols U+3190 and U+3191 -- both
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the enclosed
# CJK and Korean other symbols and the
# remaining other symbols around them
# stay.
# So do the Syloti Nagri poetry mark
# other symbols U+A828-U+A82B -- all 4
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the North
# Indic mark other symbols and the
# remaining other symbols around them
# stay.
# So does the Korean standard symbol
# other symbol U+327F -- the assigned
# form a standalone other symbol, not
# expanding through NFKC to letters or
# numbers; the enclosed CJK and Korean
# other symbols and the remaining other
# symbols around them stay.
# So do the North Indic quarter,
# placeholder and quantity mark other
# symbols U+A836, U+A837 and U+A839 --
# all 3 assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the Myanmar
# Aiton symbol other symbols and the
# remaining other symbols around them
# stay.
# So do the Myanmar symbol Aiton other
# symbols U+AA77-U+AA79 -- all 3
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the Arabic
# ligature other symbols and the
# remaining other symbols around them
# stay.
# So do the Arabic ligature other
# symbols U+FD40-U+FD4F, U+FDCF and
# U+FDFD-U+FDFF -- all 20 assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Arabic ligature letter
# forms, the rial sign and the
# remaining other symbols around them
# stay.
# So do the object replacement and
# replacement character other symbols
# U+FFFC and U+FFFD -- both assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Palmyrene fleuron other
# symbols and the remaining other
# symbols around them stay.
# So do the Palmyrene left-pointing and
# right-pointing fleuron other symbols
# U+10877 and U+10878 -- both assigned
# forms standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Manichaean sign ud other
# symbol and the remaining other
# symbols around them stay.
# So do the Manichaean sign ud and Ahom
# symbol vi other symbols U+10AC8 and
# U+1173F -- both assigned forms
# standalone other symbols, none
# expanding through NFKC to letters or
# numbers; the Tamil sign other symbols
# and the remaining other symbols
# around them stay.
# So do the Tamil sign other symbols
# U+11FD5-U+11FDC and U+11FE1-U+11FF1
# -- all 25 assigned forms standalone
# other symbols, none expanding through
# NFKC to letters or numbers; the
# Pahawh Hmong sign other symbols and
# the remaining other symbols around
# them stay.
# So do the Pahawh Hmong sign other
# symbols U+16B3C-U+16B3F and U+16B45
# -- all 5 assigned forms standalone
# other symbols, none expanding through
# NFKC to letters or numbers; the
# Duployan sign other symbol and the
# remaining other symbols around them
# stay.
# So do the Duployan sign o with cross,
# Nyiakeng Puachue Hmong circled ca,
# Indic Siyaq placeholder and Ottoman
# Siyaq marratan other symbols U+1BC9C,
# U+1E14F, U+1ECAC and U+1ED2E -- all 4
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the circled
# zero with slash other symbol and the
# remaining other symbols around them
# stay.
# So do the circled zero with slash,
# circled anticlockwise arrow, circled
# dollar sign with overlaid backslash
# and copyleft other symbols
# U+1F10D-U+1F10F and U+1F12F -- all 4
# assigned forms standalone other
# symbols, none expanding through NFKC
# to letters or numbers; the negative
# circled letter other symbols and the
# remaining other symbols around them
# stay.
# So do the circled human figure and
# mask work other symbols U+1F16F and
# U+1F1AD -- both standalone other
# symbols, neither expanding through
# NFKC to letters or numbers and
# neither encoding a letter or word;
# the negative circled letter other
# symbols and the remaining other
# symbols around them stay.
# The fullwidth broken bar U+FFE4 and
# the halfwidth forms light vertical,
# black square and white circle
# U+FFE8, U+FFED and U+FFEE fold
# through NFKC to the broken bar
# U+00A6, box drawing light vertical
# U+2502, black square U+25A0 and
# white circle U+25CB separators
# above; pinned so that incidental
# folding cannot regress. The
# fullwidth macron U+FFE3 expands
# through NFKC to a space and a
# combining macron and the fullwidth
# not sign U+FFE2 to the not sign
# U+00AC, so both stay part of the
# label, as accents stay distinct.
# So do the standalone spacing
# modifier symbols U+02C2-U+02C5,
# U+02D2-U+02D7, U+02DE-U+02DF,
# U+02E5-U+02EB, U+02ED and
# U+02EF-U+02FF -- all 37 assigned
# forms standalone modifier symbols,
# none expanding through NFKC to
# letters or numbers and none
# encoding a letter or word, the
# same way the modifier tone letters
# U+A700-U+A716 already fold; the
# modifier letters around them, the
# breve, dot above, ring above,
# ogonek, small tilde and double
# acute accent U+02D8-U+02DD, which
# expand through NFKC to a space and
# a combining accent, and the Greek
# lower numeral sign U+0375 stay.
# So do the Latin modifier symbols
# U+A720, U+A721, U+A789, U+A78A,
# U+AB5B, U+AB6A and U+AB6B -- all 7
# assigned standalone modifier symbols
# in the Latin Extended blocks, none
# expanding through NFKC to letters
# or numbers and none encoding a
# letter or word, the same way the
# spacing modifier symbols above
# fold; the modifier and Latin
# letters around them and the Greek
# lower numeral sign U+0375 stay.
# So do the Arabic presentation-form
# symbols U+FBB2-U+FBC2 -- all 17
# assigned standalone dot, bar, ring,
# small tah and wasla symbols, none
# expanding through NFKC to letters
# or numbers and none encoding a
# letter or word; the Arabic letters
# around them, the Arabic raised
# round dot U+0888, a meaning-bearing
# orthographic dot, and the Greek
# lower numeral sign U+0375 stay.
# The negative circled Latin capital
# letters U+1F150-U+1F169 and the
# regional indicator symbol letters
# U+1F1E6-U+1F1FF deliberately do not
# fold: all 52 assigned forms are
# standalone other symbols with no
# NFKC expansion, but each encodes a
# letter (regional indicator pairs
# encode country flags), so folding
# would erase label text and merge
# distinct classes. They stay part of
# the label; the neighbouring circled
# human figure U+1F16F and mask work
# symbol U+1F1AD encode no letter or
# word and still fold above.
# The circled CC U+1F16D, circled C
# with overlaid backslash U+1F16E and
# negative squared forms U+1F170-
# U+1F18F (34 assigned), and the
# squared word and abbreviation forms
# U+1F191-U+1F1AC (28 assigned),
# likewise deliberately do not fold:
# all 62 are standalone other symbols
# with no NFKC expansion, but each
# encodes the letter, word, number or
# abbreviation it encloses, so folding
# would erase label text and merge
# distinct classes. They stay part of
# the label; the neighbouring circled
# human figure U+1F16F and mask work
# symbol U+1F1AD encode no letter or
# word and still fold above, and the
# square DJ U+1F190 still expands
# through NFKC to the letters it
# abbreviates.
# The rounded symbols for fu, lu, shou,
# xi, shuangxi and cai U+1F260-U+1F265
# likewise deliberately do not fold:
# all 6 assigned forms are standalone
# other symbols with no NFKC expansion,
# but each encodes the word it names,
# so folding would erase label text and
# merge distinct classes. They stay
# part of the label, completing the
# 120 standalone other symbols with no
# NFKC expansion that stay; the
# neighbouring circled human figure
# U+1F16F encodes no letter or word and
# still folds above, and the circled
# ideograph forms U+1F250 and U+1F251
# still expand through NFKC to the
# ideographs they enclose.
# The 31 modifier symbols that do not
# fold likewise stay part of the label:
# 29 of them expand through NFKC to a
# space and one or two combining
# accents (the diaeresis, macron, acute,
# cedilla and spacing accent forms, the
# Greek tonos and breathing forms, the
# katakana-hiragana sound marks and the
# fullwidth macron), so the accent each
# carries stays distinct the same way
# accents in words stay distinct, and
# spellings expanding to the same
# accent sequence are one label. The
# remaining 2, the Greek lower numeral
# sign U+0375 and the Arabic raised
# round dot U+0888, do not expand
# through NFKC and are meaning-bearing
# marks. The standalone spacing
# modifier symbols around them encode
# no accent and still fold above.
# The parenthesized and circled Latin
# letter other symbols U+249C-U+24E9
# likewise deliberately do not fold:
# all 78 assigned forms expand through
# NFKC to the letter they enclose, the
# parenthesized forms leaving the
# letter as its own word once the
# parentheses fold and the circled forms
# joining the bare letter to its
# neighbours, so the 78 forms load as
# 52 distinct labels and folding would
# erase label text and merge distinct
# classes. They stay part of the label,
# the first 78 of the 892 other symbols
# that expand through NFKC and stay;
# the neighbouring circled human figure
# U+1F16F encodes no letter or word and
# still folds above, and the circled
# ideograph forms U+1F250 and U+1F251
# still expand through NFKC to the
# ideographs they enclose.
# The 15 math symbols that do not fold
# likewise stay part of the label: the
# not sign U+00AC and its fullwidth
# form U+FFE2, which expands through
# NFKC to the same not sign, carry
# negation; the Greek reversed lunate
# epsilon symbol U+03F6, the script
# capital P U+2118, the turned
# sans-serif capital letters
# U+2141-U+2144 and the turned
# ampersand U+214B encode letters; and
# the Arabic-Indic cube root, fourth
# root and ray U+0606-U+0608, the
# commercial minus sign U+2052 and the
# Arabic mathematical operators
# U+1EEF0 and U+1EEF1 encode operators,
# so the 15 forms load as 14 distinct
# labels. The operator symbols around
# them encode no letter or word and
# still fold above.
# The rupee sign U+20A8 and the rial
# sign U+FDFC likewise deliberately do
# not fold: of the 63 assigned currency
# symbols, 61 fold above, but these two
# expand through NFKC to the text they
# abbreviate -- the rupee sign to the
# letters "Rs" and the rial sign to the
# rial word -- so folding would erase
# label text. The Indian rupee sign
# U+20B9, the euro, cent, pound, yen
# and dollar signs encode no letters
# and still fold above; this completes
# the currency-symbol classification,
# 61 fold and 2 stay.
# The Kangxi radical other symbols
# U+2F00-U+2FD5 likewise deliberately
# do not fold: all 214 assigned forms
# expand through NFKC to the ideograph
# each radical stands for, joined to
# its neighbours, so the 214 forms load
# as 214 distinct labels and folding
# would erase label text and merge
# distinct classes. They stay part of
# the label, the next 214 of the 814
# other symbols that expand through
# NFKC and stay, leaving 600 unpinned;
# the neighbouring mother radical
# U+2E9F and simplified turtle radical
# U+2EF3 expand the same way and stay,
# while the ideographic description
# character U+2FF0 encodes no letter
# or word and still folds above.
# The telegraph month, square unit,
# limited liability, circled katakana
# and square era-name other symbols
# U+32C0-U+32FF likewise deliberately
# do not fold: all 64 assigned forms
# expand through NFKC to the month,
# unit, katakana or era text each
# abbreviates, joined to its
# neighbours, so the 64 forms load as
# 64 distinct labels and folding would
# erase label text and merge distinct
# classes. They stay part of the
# label, the next 64 of the 600 other
# symbols that expand through NFKC
# and stay, leaving 536 unpinned; the
# Korean standard symbol U+327F and
# circled postal mark U+3036 encode
# no letter or word and still fold
# above.
# The square katakana word, square
# unit and telegraph hour/day other
# symbols U+3300-U+33FF likewise
# deliberately do not fold: all 256
# assigned forms expand through NFKC
# to the word, unit or date text each
# abbreviates, joined to its
# neighbours. Ten expansions carry an
# internal division slash or period
# that folds to a space above, but
# their letters stay, and five pairs
# expand to spellings differing only
# in letter case (pA/Pa, MB/mb,
# km/KM, mV/MV, mW/MW), so
# casefolding merges each pair and
# the 256 forms load as 251 distinct
# labels. They stay part of the
# label, the next 256 of the 536
# other symbols that expand through
# NFKC and stay, leaving 280
# unpinned and completing the
# U+32C0-U+33FF range at 320 forms;
# the ideographic annotation linking
# mark U+3190 and circled human
# figure U+1F16F encode no letter or
# word and still fold above.
# The circled ideograph other symbols
# U+328A-U+32B0 likewise deliberately
# do not fold: all 39 assigned forms
# expand through NFKC to the single
# ideograph each encloses, joined to
# its neighbours, with no case-only
# pairs and no internal separator in
# any expansion, so the 39 forms load
# as 39 distinct labels and folding
# would erase label text and merge
# distinct classes. They stay part of
# the label, the next 39 of the 280
# other symbols that expand through
# NFKC and stay, leaving 241 unpinned;
# the Korean standard symbol U+327F
# and circled postal mark U+3036
# encode no letter or word and still
# fold above.
# The squared CJK ideograph other
# symbols U+1F210-U+1F23B likewise
# deliberately do not fold: all 44
# assigned forms expand through NFKC
# to the single character each
# encloses -- 43 ideographs and the
# squared katakana de U+1F213 --
# joined to its neighbours, with no
# case-only pairs and no internal
# separator in any expansion, so the
# 44 forms load as 44 distinct labels
# and folding would erase label text
# and merge distinct classes. They
# stay part of the label, the next 44
# of the 241 other symbols that expand
# through NFKC and stay, leaving 197
# unpinned; the ideographic annotation
# linking mark U+3190 and circled
# human figure U+1F16F encode no
# letter or word and still fold above.
# The squared Latin other symbols
# U+1F130-U+1F14F likewise deliberately
# do not fold: all 32 assigned forms
# expand through NFKC to the capital
# letter or letters each encloses --
# the 26 single letters A-Z plus HV,
# MV, SD, SS, PPV and WC -- joined to
# their neighbours and casefolded with
# the rest of the label, with no
# case-only pairs and no internal
# separator in any expansion, so the
# 32 forms load as 32 distinct labels
# and folding would erase label text
# and merge distinct classes. They
# stay part of the label, the next 32
# of the 197 other symbols that expand
# through NFKC and stay, leaving 165
# unpinned; the ideographic annotation
# linking mark U+3190 and circled
# human figure U+1F16F encode no
# letter or word and still fold above.
# The parenthesized Hangul other
# symbols U+3200-U+321E likewise
# deliberately do not fold: all 31
# assigned forms expand through NFKC
# to a parenthesized Hangul jamo,
# syllable or Korean word, and the
# parentheses in each expansion fold
# to spaces, so the Hangul text stays
# as its own word between its
# neighbours and the spaced and
# unspaced spellings load as the same
# label, with no case-only pairs, so
# the 31 forms load as 31 distinct
# labels and folding the symbols
# themselves would erase label text
# and merge distinct classes. They
# stay part of the label, the next 31
# of the 165 other symbols that expand
# through NFKC and stay, leaving 134
# unpinned; the Korean standard symbol
# U+327F and circled postal mark
# U+3036 encode no letter or word and
# still fold above.
# The circled Hangul other symbols
# U+3260-U+327E likewise deliberately do
# not fold: all 31 assigned forms expand
# through NFKC to the Hangul text each
# encloses -- 14 jamo, 14 syllables in
# -a, the Korean words chamko and jueui,
# and the syllable ieung u -- joined to
# their neighbours, with no case-only
# pairs and no internal separator in any
# expansion, so the 31 forms load as 31
# distinct labels and folding would
# erase label text and merge distinct
# classes. They stay part of the label,
# the next 31 of the 134 other symbols
# that expand through NFKC and stay,
# leaving 103 unpinned; the Korean
# standard symbol U+327F and circled
# postal mark U+3036 encode no letter or
# word and still fold above.
# The parenthesized Latin other symbols
# U+1F110-U+1F12E likewise deliberately
# do not fold: the 31 assigned forms are
# the 26 parenthesized capital letters
# A-Z, the tortoise shell bracketed S,
# the circled italic C and R, and the
# circled CD and WZ. Parentheses and
# tortoise shell brackets in the
# expansions fold to spaces, so those
# letters stay as their own word, while
# the circled forms expand to letters
# joined to their neighbours and
# casefolded; the bracketed S and
# parenthesized S both load as the same
# spaced s label, so the 31 forms load
# as 30 distinct labels and folding the
# symbols themselves would erase label
# text and merge distinct classes. They
# stay part of the label, the next 31 of
# the 103 other symbols that expand
# through NFKC and stay, leaving 72
# unpinned; the ideographic annotation
# linking mark U+3190 and circled human
# figure U+1F16F encode no letter or
# word and still fold above.
# The parenthesized ideograph other
# symbols U+322A-U+3247 likewise
# deliberately do not fold: the 30
# assigned forms are the 26
# parenthesized ideographs
# U+322A-U+3243 and the four circled
# ideographs U+3244-U+3247 (question,
# kindergarten, school and koto).
# Parentheses in the parenthesized
# expansions fold to spaces, so each
# ideograph stays as its own word and
# the spaced and unspaced spellings
# load as the same label, while the
# circled forms expand to the bare
# ideograph joined to their
# neighbours; with no case-only pairs,
# the 30 forms load as 30 distinct
# labels and folding the symbols
# themselves would erase label text
# and merge distinct classes. They
# stay part of the label, the next 30
# of the 72 other symbols that expand
# through NFKC and stay, leaving 42
# unpinned; the ideographic annotation
# linking mark U+3190 and circled
# human figure U+1F16F encode no
# letter or word and still fold above.
# The ideographic annotation other
# symbols U+3196-U+319F likewise
# deliberately do not fold: all 10
# assigned forms expand through NFKC
# to the single ideograph each stands
# for -- top, middle, bottom, first,
# second, third, fourth, heaven,
# earth and man -- joined to their
# neighbours, with no case-only pairs
# and no internal separator in any
# expansion, so the 10 forms load as
# 10 distinct labels and folding
# would erase label text and merge
# distinct classes. They stay part of
# the label, the next 10 of the 42
# other symbols that expand through
# NFKC and stay, leaving 32 unpinned;
# the neighbouring ideographic
# annotation linking mark U+3190 and
# reverse mark U+3191 expand to no
# letter or word and still fold above.
# The tortoise shell bracketed CJK
# other symbols U+1F240-U+1F248
# likewise deliberately do not fold:
# all 9 assigned forms expand through
# NFKC to the tortoise shell brackets
# U+3014/U+3015 around the single
# ideograph each encloses -- origin,
# three, two, safety, point, strike,
# steal, victory and defeat. The
# brackets are separators and fold to
# spaces, so each ideograph stays as
# its own word between its neighbours
# and the spaced and unspaced
# spellings load as the same label;
# with no case-only pairs, the 9 forms
# load as 9 distinct labels and
# folding the symbols themselves would
# erase label text and merge distinct
# classes. They stay part of the
# label, the next 9 of the 32 other
# symbols that expand through NFKC
# and stay, leaving 23 unpinned; the
# ideographic annotation linking mark
# U+3190 and circled human figure
# U+1F16F encode no letter or word
# and still fold above.
# The letterlike other symbols
# likewise deliberately do not fold:
# the 11 assigned forms that expand
# through NFKC are account of U+2100,
# addressed to the subject U+2101,
# degree Celsius U+2103, care of
# U+2105, cada una U+2106, degree
# Fahrenheit U+2109, numero sign
# U+2116, service mark U+2120,
# telephone sign U+2121, trade mark
# sign U+2122 and facsimile sign
# U+213B. The slash in the a/c, a/s,
# c/o and c/u expansions and the
# degree sign in the Celsius and
# Fahrenheit expansions fold to
# spaces, while the numero, service,
# telephone, trade and facsimile
# expansions join their neighbours
# casefolded; with no case-only
# pairs, the 11 forms load as 11
# distinct labels and folding the
# symbols themselves would erase label
# text and merge distinct classes.
# They stay part of the label, the
# next 11 of the 23 other symbols
# that expand through NFKC and stay,
# leaving 12 unpinned; the centre
# line symbol U+2104 and sound
# recording copyright U+2117 encode
# no letter or word and still fold
# above.
# The radical, partnership and raised
# other symbols likewise deliberately
# do not fold: the 6 assigned forms
# that expand through NFKC are CJK
# radical mother U+2E9F, CJK radical
# c-simplified turtle U+2EF3,
# partnership sign U+3250 and raised
# MC U+1F16A, MD U+1F16B and MR
# U+1F16C signs. The radicals expand
# to the single ideograph each stands
# for and the partnership and raised
# signs to the letters they abbreviate
# (PTE, MC, MD, MR), all joined to
# their neighbours casefolded, so the
# spaced spelling stays distinct from
# the joined one; with no case-only
# pairs and no internal separator in
# any expansion, the 6 forms load as
# 6 distinct labels and folding the
# symbols themselves would erase label
# text and merge distinct classes.
# They stay part of the label, the
# next 6 of the 12 other symbols that
# expand through NFKC and stay,
# leaving 6 unpinned; the neighbouring
# CJK radical death U+2E9E and circled
# human figure U+1F16F encode no
# letter or word and still fold above.
# The square DJ, square kana and
# circled ideograph advantage/accept
# other symbols likewise deliberately
# do not fold: the last 6 assigned
# forms that expand through NFKC are
# square DJ U+1F190, square hiragana
# hoka U+1F200, squared katakana koko
# U+1F201 and sa U+1F202, and circled
# ideograph advantage U+1F250 and
# accept U+1F251. Each expands to the
# letters, kana or ideograph it
# stands for (DJ, hoka, koko, sa,
# advantage and accept ideographs),
# joined to its neighbours casefolded,
# so the spaced spelling stays
# distinct from the joined one; with
# no case-only pairs and no internal
# separator in any expansion, the 6
# forms load as 6 distinct labels and
# folding the symbols themselves would
# erase label text and merge distinct
# classes. They stay part of the
# label, the last 6 of the 6 other
# symbols that expand through NFKC
# and stay, leaving 0 unpinned and
# completing the So NFKC-expanding
# stay set at 892 forms; the
# ideographic annotation linking mark
# U+3190 and circled human figure
# U+1F16F encode no letter or word
# and still fold above.
# The musical-note other symbols fold
# as label separators: the 13 named
# forms are quarter note U+2669,
# eighth note U+266A, beamed eighth
# notes U+266B, beamed sixteenth
# notes U+266C, music flat sign
# U+266D, music natural sign U+266E,
# musical keyboard with jacks
# U+1F398, beamed ascending musical
# notes U+1F39C, beamed descending
# musical notes U+1F39D, musical
# note U+1F3B5, multiple musical
# notes U+1F3B6, musical keyboard
# U+1F3B9 and musical score U+1F3BC.
# They fold through the broad
# miscellaneous-symbols and
# pictographs ranges below and none
# expands through NFKC to letters or
# numbers, so all 13 load as one
# label; the neighbouring music
# sharp sign U+266F is a math symbol
# and folds with those below.
# The last spacing modifier symbols
# that fold are Greek varia U+1FEF,
# fullwidth circumflex accent U+FF3E
# and fullwidth grave accent U+FF40:
# none is matched directly below and
# each folds only through NFKC, the
# varia and fullwidth grave to the
# grave accent U+0060 and the
# fullwidth circumflex to the
# circumflex accent U+005E, so
# removing either target would
# silently split one class. They
# complete the Sk fold set at 94
# forms; the diaeresis, macron and
# breve, which expand to a space and
# a combining accent, still stay.
# The last currency symbols that fold are the fullwidth
# dollar sign U+FF04, fullwidth cent sign U+FFE0,
# fullwidth pound sign U+FFE1, fullwidth yen sign U+FFE5
# and fullwidth won sign U+FFE6: none is matched directly
# below and each folds only through NFKC, to the dollar
# sign U+0024, cent sign U+00A2, pound sign U+00A3, yen
# sign U+00A5 and won sign U+20A9, so removing any target
# would silently split one class. They complete the Sc
# fold set at 61 forms; the rupee sign U+20A8 and rial
# sign U+FDFC, which expand to the text they abbreviate,
# still stay, and the small dollar sign U+FE69 folds
# through the small-forms range below.
# The last math symbols that fold only through NFKC are
# the superscript plus, minus and equals signs
# U+207A-U+207C, subscript plus, minus and equals signs
# U+208A-U+208C, double-struck n-ary summation U+2140,
# Hebrew letter alternative plus sign U+FB29, fullwidth
# plus, less-than, equals, greater-than, vertical line and
# tilde U+FF0B, U+FF1C-U+FF1E, U+FF5C and U+FF5E,
# halfwidth leftwards, upwards, rightwards and downwards
# arrows U+FFE9-U+FFEC, and the mathematical bold, italic,
# bold italic and sans-serif bold nabla and partial
# differential forms U+1D6C1, U+1D6DB, U+1D6FB, U+1D715,
# U+1D735, U+1D74F, U+1D76F, U+1D789, U+1D7A9 and U+1D7C3:
# none is matched directly below and each expands through
# NFKC to a separator already folded (plus, minus, equals,
# summation, less-than, greater-than, vertical line,
# tilde, arrow, nabla or partial differential), so
# removing a target would silently split one class. They
# complete the Sm fold set at 933 forms; the 15 meaning-
# bearing math symbols above, including the not sign and
# its fullwidth form, still stay.
# The last space, line and paragraph separators that fold
# are the no-break space U+00A0, ogham space mark U+1680,
# en and em quads U+2000-U+2001, en, em, three-per-em,
# four-per-em, six-per-em, figure, punctuation, thin and
# hair spaces U+2002-U+200A, line separator U+2028,
# paragraph separator U+2029, narrow no-break space
# U+202F and medium mathematical space U+205F: each folds
# only incidentally through the whitespace class below
# (14 also expand through NFKC to the space U+0020; the
# ogham space mark and the line and paragraph separators
# do not), so narrowing the class would silently split
# one class. They complete the Z fold set at 19 forms;
# no separator stays, and the space and ideographic
# space U+3000 were already pinned.
# The last open and close punctuation brackets that fold
# only through NFKC are the superscript left and right
# parentheses U+207D-U+207E, subscript left and right
# parentheses U+208D-U+208E, fullwidth left and right
# square brackets U+FF3B and U+FF3D, fullwidth left and
# right curly brackets U+FF5B and U+FF5D, fullwidth left
# and right white parentheses U+FF5F-U+FF60 and
# halfwidth left and right corner brackets
# U+FF62-U+FF63: none is matched directly below and each
# expands through NFKC to a bracket separator already
# folded (parenthesis, square, curly, white or corner
# bracket), so removing a target would silently split
# one class. They complete the Ps/Pe fold set at 156
# forms; no bracket stays, and the fullwidth parentheses
# U+FF08-U+FF09 were the only NFKC-only brackets already
# pinned.
# The last other punctuation marks that fold are the
# Greek question mark U+037E, Greek ano teleia U+0387,
# one and two dot leaders U+2024-U+2025, horizontal
# ellipsis U+2026, triple prime U+2034, reversed
# double and triple primes U+2036-U+2037, double
# exclamation mark U+203C, overline U+203E, double
# question mark U+2047, question exclamation mark
# U+2048, exclamation question mark U+2049, quadruple
# prime U+2057, Meetei Mayek cheikhan U+AAF0,
# fullwidth quotation mark U+FF02, fullwidth percent
# sign U+FF05, fullwidth apostrophe U+FF07, fullwidth
# asterisk U+FF0A, fullwidth full stop U+FF0E,
# fullwidth solidus U+FF0F, fullwidth question mark
# U+FF1F, halfwidth ideographic full stop U+FF61 and
# halfwidth ideographic comma U+FF64: only the
# cheikhan is matched directly below and the other 23
# expand through NFKC to separators already folded,
# so removing a target would silently split one
# class. They complete the Po fold set at 628 forms;
# no other punctuation stays.
# The last dash punctuation mark that folds is the
# fullwidth hyphen-minus U+FF0D, expanding through
# NFKC to the hyphen-minus, completing the Pd fold
# set at 26 forms with no dash staying. The only
# combining marks that fold are the musical symbol
# combining stem U+1D165 and combining flags
# U+1D16E-U+1D172 and the combining overline U+0305,
# combining double low line U+0333 and combining
# long solidus overlay U+0338, matched directly
# below (the nonspacing three as expansion marks);
# they complete the Mc and Mn fold sets at 6 and 3
# forms, and the remaining combining marks stay.
# No enclosing combining mark folds: all 13 assigned
# forms (the combining Cyrillic hundred thousands
# sign U+0488 and millions sign U+0489, combining
# parentheses overlay U+1ABE, combining enclosing
# circle U+20DD, square U+20DE, diamond U+20DF,
# circle backslash U+20E0, screen U+20E2, keycap
# U+20E3 and upward pointing triangle U+20E4, and
# the combining Cyrillic ten millions sign U+A670,
# hundred millions sign U+A671 and thousand millions
# sign U+A672) stay part of the label, none
# expanding through NFKC and none matched below, so
# folding one would erase the enclosure its label
# carries and merge distinct classes.
# The nonspacing combining marks that change under
# NFKC also stay: the combining grave tone mark
# U+0340, acute tone mark U+0341, Greek koronis
# U+0343 and Greek dialytika tonos U+0344, and the
# Tibetan vowel signs and subjoined letters U+0F73,
# U+0F75-U+0F79, U+0F81, U+0F93, U+0F9D, U+0FA2,
# U+0FA7, U+0FAC and U+0FB9 (17 forms) canonicalise
# to their decomposed spellings, so the canonical
# spelling loads as the same label, but none folds
# to a separator; the remaining 1965 nonspacing
# marks that stay are unchanged under NFKC.
# The spacing combining marks of the Indic blocks
# U+0900-U+0D7F also stay: the Devanagari 11, Bengali
# 10, Gurmukhi 4, Gujarati 7, Oriya 9, Tamil 11,
# Telugu 7, Kannada 15 and Malayalam 12 forms (86 in
# all) none expand through NFKC and none are matched
# below, so folding one would erase the vowel or sign
# its label carries and merge distinct classes; 360
# of the 446 spacing combining marks that stay remain
# unpinned.
# The decimal digits that change under NFKC also stay:
# the fullwidth digits U+FF10-U+FF19, mathematical
# bold, double-struck, sans-serif, sans-serif bold
# and monospace digits U+1D7CE-U+1D7FF and segmented
# digits U+1FBF0-U+1FBF9 (70 forms) canonicalise to
# their plain ASCII digits, so the styled and plain
# spellings load as the same label, but none folds to
# a separator; the remaining 610 decimal digits that
# stay are unchanged under NFKC.
# The spacing combining marks of the Sinhala,
# Tibetan and Myanmar blocks U+0D80-U+109F, the next
# range after the Indic blocks, also stay: the
# Sinhala 15, Tibetan 3 and Myanmar 30 forms (48 in
# all) none expand through NFKC and none are matched
# below, so folding one would erase the vowel, sign
# or tone its label carries and merge distinct
# classes; 312 of the 446 spacing combining marks
# that stay remain unpinned.
# The other-number forms that change under NFKC also
# stay: the superscripts, subscripts and vulgar
# fractions U+00B2-U+00B3, U+00B9, U+00BC-U+00BE,
# U+2070, U+2074-U+2079, U+2080-U+2089,
# U+2150-U+215F and U+2189, circled, parenthesized
# and full-stop numbers U+2460-U+249B and U+24EA,
# ideographic annotation marks U+3192-U+3195,
# parenthesized and circled ideographs and circled
# numbers U+3220-U+3229, U+3251-U+325F,
# U+3280-U+3289 and U+32B1-U+32BF, and digit full
# stop and comma forms U+1F100-U+1F10A (166 forms)
# canonicalise to their plain digits, fraction or
# ideograph spellings, so styled and plain spellings
# that canonicalise alike load as the same label,
# but none folds to a separator; the remaining 719
# other numbers that stay are unchanged under NFKC.
# The spacing combining marks of the Tagalog
# through Batak blocks U+1700-U+1BFF, the next
# range after the Sinhala, Tibetan and Myanmar
# blocks, also stay: the Tagalog 1, Hanunoo 1,
# Khmer 11, Limbu 15, Buginese 2, Tai Tham 11,
# Balinese 10, Sundanese 5 and Batak 7 forms (63
# in all) none expand through NFKC and none are
# matched below, so folding one would erase the
# vowel, sign or subjoined letter its label
# carries and merge distinct classes; 249 of the
# 446 spacing combining marks that stay remain
# unpinned.
# The letter-number forms that change under NFKC
# also stay: the Roman numerals U+2160-U+216F,
# small Roman numerals U+2170-U+217F and Hangzhou
# numerals U+3038-U+303A (35 forms) canonicalise
# to their plain letter or ideograph spellings,
# so upper, small and plain spellings that
# canonicalise alike load as the same label after
# case folding, but none folds to a separator;
# the remaining 201 letter numbers that stay are
# unchanged under NFKC.
# The spacing combining marks of the Lepcha
# through Meetei Mayek blocks U+1C24-U+ABFF,
# the next range after the Tagalog through
# Batak blocks, also stay: the Lepcha 10,
# Vedic 2, Hangul tone mark 2, Syloti Nagri
# 3, Saurashtra 18, Rejang 2, Javanese 8,
# Cham 5, Myanmar extended 2 and Meetei
# Mayek 11 forms (63 in all) none expand
# through NFKC and none are matched below,
# so folding one would erase the vowel,
# sign or subjoined letter its label carries
# and merge distinct classes; 186 of the 446
# spacing combining marks that stay remain
# unpinned.
# The letter numbers of the basic
# multilingual plane that stay unchanged
# under NFKC also stay: the Runic symbols 3
# (U+16EE-U+16F0), Roman numeral late and
# early forms 7 (U+2180-U+2182,
# U+2185-U+2188), ideographic number zero
# and Hangzhou numerals 10 (U+3007,
# U+3021-U+3029) and Bamum letters 10
# (U+A6E6-U+A6EF) forms (30 in all) none
# expand through NFKC and none are matched
# below, so folding one would erase the
# number its label carries and merge
# distinct classes; 171 of the 201 letter
# numbers that stay unchanged under NFKC
# remain unpinned.
# The spacing combining marks of the Brahmi
# through Siddham blocks U+11000-U+115BE, the
# next range after the Lepcha through Meetei
# Mayek blocks, also stay: the Brahmi 2,
# Kaithi 6, Chakma 3, Sharada 7, Khojki 6,
# Khudawadi 3, Grantha 16, Newa 6, Tirhuta 9
# and Siddham 8 forms (66 in all) none expand
# through NFKC and none are matched below, so
# folding one would erase the vowel, sign or
# virama its label carries and merge distinct
# classes; 120 of the 446 spacing combining
# marks that stay remain unpinned.
# The Greek acrophonic letter numbers
# U+10140-U+10174 that stay unchanged under
# NFKC also stay: the 53 contiguous forms from
# the Attic one quarter through the Stratian
# fifty mnas none expand through NFKC and none
# are matched below, so folding one would
# erase the number its label carries and merge
# distinct classes; 118 of the 201 letter
# numbers that stay unchanged under NFKC
# remain unpinned.
# The spacing combining marks of the Modi through Kawi blocks
# U+11630-U+11F41, the next range after the Brahmi through Siddham
# blocks, also stay: the Modi 6, Takri 4, Ahom 3, Dogra 4, Dives Akuru
# 11, Nandinagari 8, Zanabazar Square 1, Soyombo 3, Bhaiksuki 2,
# Marchen 3, Gunjala Gondi 8, Makasar 2 and Kawi 6 forms (61 in all)
# none expand through NFKC and none are matched below, so folding one
# would erase the vowel, sign or virama its label carries and merge
# distinct classes; 59 of the 446 spacing combining marks that stay
# remain unpinned.
# The Gothic, Old Persian and first Cuneiform letter numbers that stay
# unchanged under NFKC also stay: the Gothic 2 (U+10341, U+1034A), Old
# Persian 5 (U+103D1-U+103D5) and Cuneiform numeric 48
# (U+12400-U+1242F) forms (55 in all) none expand through NFKC and
# none are matched below, so folding one would erase the number its
# label carries and merge distinct classes; 63 of the 201 letter
# numbers that stay unchanged under NFKC remain unpinned.
# The final spacing combining marks that stay, the next forms after
# the Modi through Kawi blocks, also stay: the Miao 55
# (U+16F51-U+16F87), Vietnamese alternate reading marks 2
# (U+16FF0-U+16FF1) and musical 2 (U+1D166, U+1D16D) forms (59 in
# all) none expand through NFKC and none are matched below, so
# folding one would erase the vowel, sign or mark its label carries
# and merge distinct classes; 0 of the 446 spacing combining marks
# that stay remain unpinned, closing the Mc stay class.
# The final Cuneiform letter numbers that stay unchanged under NFKC
# also stay: the 63 contiguous Cuneiform numeric signs
# U+12430-U+1246E none expand through NFKC and none are matched
# below, so folding one would erase the number its label carries and
# merge distinct classes; 0 of the 201 letter numbers that stay
# unchanged under NFKC remain unpinned, closing the Nl unchanged
# class.
# The first nonspacing combining marks that stay unchanged
# under NFKC also stay: the combining diacritical marks
# U+0300-U+033E except the three already folding in that
# range (U+0305, U+0333, U+0338) forms (60 in all) none
# expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and
# merge distinct classes; eight compose with a preceding
# "r" under NFKC without folding away. 1,905 of the 1,965
# nonspacing combining marks that stay unchanged under
# NFKC remain unpinned.
# The first other numbers that stay unchanged under NFKC
# also stay: the Bengali currency 6 (U+09F4-U+09F9), Oriya
# fractions 6 (U+0B72-U+0B77), Tamil numbers 3
# (U+0BF0-U+0BF2), Telugu fraction digits 7
# (U+0C78-U+0C7E), Malayalam fractions and numbers 16
# (U+0D58-U+0D5E, U+0D70-U+0D78), Tibetan half digits 10
# (U+0F2A-U+0F33) and first Ethiopic digits and numbers 12
# (U+1369-U+1374) forms (60 in all) none expand through
# NFKC and none are matched below, so folding one would
# erase the number its label carries and merge distinct
# classes; 659 of the 719 other numbers that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under
# NFKC also stay: the combining double overline U+033F, the Greek
# perispomeni U+0342, the Greek ypogegrammeni through combining
# Latin small letter x forms U+0345-U+036F (43), the Cyrillic
# marks U+0483-U+0487 (5) and the Hebrew accents U+0591-U+059A
# (10), from the double overline U+033F through the Hebrew accent
# yetiv U+059A; the four marks in that span that change under NFKC
# (U+0340, U+0341, U+0343 and U+0344) are not in the unchanged
# set; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the accent or mark its label
# carries and merge distinct classes; the Greek ypogegrammeni
# U+0345 casefolds to the small iota U+03B9 without folding away.
# 1,845 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay:
# the final Ethiopic numbers 8 (U+1375-U+137C), Khmer lek attak
# symbols 10 (U+17F0-U+17F9), New Tai Lue tham digit one U+19DA,
# circled numbers 21 (U+24EB-U+24FF: negative circled eleven
# through twenty, double circled one through ten and negative
# circled zero), Coptic fraction one half U+2CFD, circled numbers
# on black squares 8 (U+3248-U+324F), North Indic fractions 6
# (U+A830-U+A835) and first Aegean numbers 5 (U+10107-U+1010B),
# from the Ethiopic number forty U+1375 through the Aegean number
# five U+1010B; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the number its
# label carries and merge distinct classes; 599 of the 719 other
# numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under
# NFKC also stay: the Hebrew accents, marks and points
# U+059B-U+05BD (35), U+05BF, U+05C1-U+05C2, U+05C4-U+05C5 and
# U+05C7 (41 Hebrew forms in all), the Arabic signs and small
# marks U+0610-U+061A (11) and the Arabic vowel marks
# U+064B-U+0652 (8), from the Hebrew accent tevir U+059B
# through the Arabic sukun U+0652; the 60 forms none expand
# through NFKC and none are matched below, so folding one
# would erase the accent or mark its label carries and merge
# distinct classes; 1,785 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also
# stay: the remaining Aegean numbers 40 (U+1010C-U+10133),
# Greek fraction and zero signs 6 (U+10175-U+10178,
# U+1018A-U+1018B) and first Coptic epact digits and numbers
# 14 (U+102E1-U+102EE), from the Aegean number six U+1010C
# through the Coptic epact number sixty U+102EE; the 60 forms
# none expand through NFKC and none are matched below, so
# folding one would erase the number its label carries and
# merge distinct classes; 539 of the 719 other numbers that
# stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under
# NFKC also stay: the Arabic maddah through wavy hamza marks
# U+0653-U+065F (13), the Arabic superscript alef U+0670, the
# Arabic small high and low marks U+06D6-U+06DC (7),
# U+06DF-U+06E4 (6), U+06E7-U+06E8 and U+06EA-U+06ED (4), the
# Syriac superscript alaph U+0711 and the Syriac vowel and dot
# marks U+0730-U+0749 (26), from the Arabic maddah above
# U+0653 through the Syriac music U+0749; the 60 forms none
# expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and
# merge distinct classes; 1,725 of the 1,965 nonspacing
# combining marks that stay unchanged under NFKC remain
# unpinned.
# The next other numbers that stay unchanged under NFKC also
# stay: the remaining Coptic epact numbers 13
# (U+102EF-U+102FB), Old Italic numerals 4 (U+10320-U+10323),
# Imperial Aramaic numbers 8 (U+10858-U+1085F), Palmyrene
# numbers 7 (U+10879-U+1087F), Nabataean numbers 9
# (U+108A7-U+108AF), Hatran numbers 5 (U+108FB-U+108FF),
# Phoenician numbers 6 (U+10916-U+1091B) and Meroitic cursive
# fractions and numbers 8 (U+109BC-U+109BD, U+109C0-U+109C5),
# from the Coptic epact number sixty U+102EF through the
# Meroitic cursive number six U+109C5; the 60 forms none
# expand through NFKC and none are matched below, so folding
# one would erase the number its label carries and merge
# distinct classes; 479 of the 719 other numbers that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Syriac barrekh U+074A, the Thaana vowel signs and
# sukun U+07A6-U+07B0 (11), the Nko combining tone, nasalization and
# double dot marks U+07EB-U+07F3 (9), the Nko dantayalan U+07FD, the
# Samaritan marks and vowel signs U+0816-U+0819 (4), U+081B-U+0823
# (9), U+0825-U+0827 (3) and U+0829-U+082D (5), the Mandaic
# affrication, vocalization and gemination marks U+0859-U+085B (3)
# and the Arabic small high and low marks U+0898-U+089F (8) and
# U+08CA-U+08CF (6), from the Syriac barrekh U+074A through the
# Arabic large round dot below U+08CF; the 60 forms none expand
# through NFKC and none are matched below, so folding one would
# erase the accent or mark its label carries and merge distinct
# classes; 1,665 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay:
# the remaining Meroitic cursive numbers and fractions 56
# (U+109C6-U+109CF and U+109D2-U+109FF) and the first Kharoshthi
# digits 4 (U+10A40-U+10A43), from the Meroitic cursive number seven
# U+109C6 through the Kharoshthi digit four U+10A43; the 60 forms
# none expand through NFKC and none are matched below, so folding
# one would erase the number its label carries and merge distinct
# classes; 419 of the 719 other numbers that stay unchanged under
# NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Arabic small high and low, curly, tone, open and
# arrowhead marks U+08D0-U+08E1 (18) and U+08E3-U+08FF (29), the
# Devanagari inverted candrabindu, candrabindu and anusvara
# U+0900-U+0902 (3), the Devanagari vowel sign oe U+093A, the
# Devanagari sign nukta U+093C and the Devanagari vowel signs
# U+0941-U+0948 (8), from the Arabic sukun below U+08D0 through the
# Devanagari vowel sign ai U+0948; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the
# accent or mark its label carries and merge distinct classes; 1,605
# of the 1,965 nonspacing combining marks that stay unchanged under
# NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay: the
# remaining Kharoshthi numbers and fraction 5 (U+10A44-U+10A48), Old
# South Arabian numbers 2 (U+10A7D-U+10A7E), Old North Arabian numbers
# 3 (U+10A9D-U+10A9F), Manichaean numbers 5 (U+10AEB-U+10AEF),
# Inscriptional Parthian numbers 8 (U+10B58-U+10B5F), Inscriptional
# Pahlavi numbers 8 (U+10B78-U+10B7F), Psalter Pahlavi numbers 7
# (U+10BA9-U+10BAF), Old Hungarian numbers 6 (U+10CFA-U+10CFF) and the
# first Rumi digits and numbers 16 (U+10E60-U+10E6F), from the
# Kharoshthi number ten U+10A44 through the Rumi number seventy
# U+10E6F; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the number its label carries and
# merge distinct classes; 359 of the 719 other numbers that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Devanagari sign virama U+094D, the Devanagari stress,
# grave, acute and vowel signs U+0951-U+0957 (7), the Devanagari vowel
# signs vocalic l and ll U+0962-U+0963 (2), the Bengali sign candrabindu
# U+0981, the Bengali sign nukta U+09BC, the Bengali vowel signs
# U+09C1-U+09C4 (4), the Bengali sign virama U+09CD, the Bengali vowel
# signs vocalic l and ll U+09E2-U+09E3 (2), the Bengali sandhi mark
# U+09FE, the Gurmukhi sign adak bindi and sign bindi U+0A01-U+0A02 (2),
# the Gurmukhi sign nukta U+0A3C, the Gurmukhi vowel signs U+0A41-U+0A42
# (2), U+0A47-U+0A48 (2) and U+0A4B-U+0A4D (3), the Gurmukhi sign udaat
# U+0A51, the Gurmukhi tippi and addak U+0A70-U+0A71 (2), the Gurmukhi
# sign yakash U+0A75, the Gujarati sign candrabindu and sign anusvara
# U+0A81-U+0A82 (2), the Gujarati sign nukta U+0ABC, the Gujarati vowel
# signs U+0AC1-U+0AC5 (5) and U+0AC7-U+0AC8 (2), the Gujarati sign
# virama U+0ACD, the Gujarati vowel signs vocalic l and ll U+0AE2-U+0AE3
# (2), the Gujarati sukun, shadda, maddah and nukta marks U+0AFA-U+0AFF
# (6), the Oriya sign candrabindu U+0B01, the Oriya sign nukta U+0B3C,
# the Oriya vowel sign i U+0B3F and the Oriya vowel signs U+0B41-U+0B44
# (4), from the Devanagari sign virama U+094D through the Oriya vowel
# sign vocalic rr U+0B44; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the accent or mark its
# label carries and merge distinct classes; 1,545 of the 1,965
# nonspacing combining marks that stay unchanged under NFKC remain
# unpinned.
# The next other numbers that stay unchanged under NFKC also stay: the
# remaining Rumi numbers and fractions 15 (U+10E70-U+10E7E), Old Sogdian
# numbers and fraction 10 (U+10F1D-U+10F26), Sogdian numbers 4
# (U+10F51-U+10F54), Chorasmian numbers 7 (U+10FC5-U+10FCB), Brahmi
# numbers 20 (U+11052-U+11065) and the first Sinhala archaic digits 4
# (U+111E1-U+111E4), from the Rumi number eighty U+10E70 through the
# Sinhala archaic digit four U+111E4; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the number
# its label carries and merge distinct classes; 299 of the 719 other
# numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Oriya sign virama U+0B4D, the Oriya sign overline
# and ai length mark U+0B55-U+0B56 (2), the Oriya vowel signs
# vocalic l and ll U+0B62-U+0B63 (2), the Tamil sign anusvara
# U+0B82, the Tamil vowel sign ii U+0BC0, the Tamil sign virama
# U+0BCD, the Telugu sign combining candrabindu above U+0C00, the
# Telugu sign combining anusvara above U+0C04, the Telugu sign nukta
# U+0C3C, the Telugu vowel signs U+0C3E-U+0C40 (3), U+0C46-U+0C48
# (3) and U+0C4A-U+0C4C (3), the Telugu sign virama U+0C4D, the
# Telugu length and ai length marks U+0C55-U+0C56 (2), the Telugu
# vowel signs vocalic l and ll U+0C62-U+0C63 (2), the Kannada sign
# candrabindu U+0C81, the Kannada sign nukta U+0CBC, the Kannada
# vowel sign i U+0CBF, the Kannada vowel sign e U+0CC6, the Kannada
# vowel sign au and sign virama U+0CCC-U+0CCD (2), the Kannada vowel
# signs vocalic l and ll U+0CE2-U+0CE3 (2), the Malayalam sign
# combining anusvara above and sign candrabindu U+0D00-U+0D01 (2),
# the Malayalam sign vertical bar virama and sign circular virama
# U+0D3B-U+0D3C (2), the Malayalam vowel signs U+0D41-U+0D44 (4),
# the Malayalam sign virama U+0D4D, the Malayalam vowel signs
# vocalic l and ll U+0D62-U+0D63 (2), the Sinhala sign candrabindu
# U+0D81, the Sinhala sign al-lakuna U+0DCA, the Sinhala vowel signs
# U+0DD2-U+0DD4 (3) and U+0DD6, the Thai character mai han-akat
# U+0E31, the Thai characters U+0E34-U+0E3A (7) and the Thai
# character maitai khu and mai ek U+0E47-U+0E48 (2), from the Oriya
# sign virama U+0B4D through the Thai character mai ek U+0E48; the
# 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the accent or mark its label carries and
# merge distinct classes; 1,485 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay:
# the remaining Sinhala archaic digits and numbers 16
# (U+111E5-U+111F4), Ahom numbers 2 (U+1173A-U+1173B), Warang Citi
# numbers 9 (U+118EA-U+118F2), Bhaiksuki numbers and hundreds unit
# mark 19 (U+11C5A-U+11C6C) and the first Tamil fractions 14
# (U+11FC0-U+11FCD), from the Sinhala archaic digit five U+111E5
# through the Tamil fraction three twentieths U+11FCD; the 60 forms
# none expand through NFKC and none are matched below, so folding
# one would erase the number its label carries and merge distinct
# classes; 239 of the 719 other numbers that stay unchanged under
# NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Thai characters U+0E49-U+0E4E (6), the Lao vowel
# signs U+0EB1 and U+0EB4-U+0EBC (10), the Lao tone, cancellation,
# niggahita and yamakkan marks U+0EC8-U+0ECE (7), the Tibetan
# astrological signs U+0F18-U+0F19 (2), the Tibetan marks U+0F35,
# U+0F37 and U+0F39 (3), the Tibetan vowel signs and sign rjes su nga
# ro U+0F71, U+0F72, U+0F74 and U+0F7A-U+0F7E (8), the Tibetan vowel
# sign reversed i and signs U+0F80 and U+0F82-U+0F84 (4), the Tibetan
# signs lci rtags and yang rtags U+0F86-U+0F87 (2) and the Tibetan
# subjoined signs and letters U+0F8D-U+0F92 (6), U+0F94-U+0F97 (4),
# U+0F99-U+0F9C (4) and U+0F9E-U+0FA1 (4), from the Thai character mai
# tho U+0E49 through the Tibetan subjoined letter da U+0FA1; the 60
# forms none expand through NFKC and none are matched below, so
# folding one would erase the accent or mark its label carries and
# merge distinct classes; 1,425 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay: the
# remaining Tamil fractions 7 (U+11FCE-U+11FD4), Pahawh Hmong numbers
# 7 (U+16B5B-U+16B61), Medefaidrin digits and numbers 23
# (U+16E80-U+16E96), Kaktovik numerals 20 (U+1D2C0-U+1D2D3) and the
# first Mayan numerals 3 (U+1D2E0-U+1D2E2), from the Tamil fraction
# three sixteenths U+11FCE through the Mayan numeral two U+1D2E2; the
# 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the number its label carries and merge
# distinct classes; 179 of the 719 other numbers that stay unchanged
# under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the remaining Tibetan subjoined letters U+0FA3-U+0FA6 (4),
# U+0FA8-U+0FAB (4) and U+0FAD-U+0FB8 (12), the Tibetan subjoined fixed-
# form letters U+0FBA-U+0FBC (3), the Tibetan symbol padma gdan U+0FC6,
# the Myanmar vowel signs U+102D-U+1030 (4) and U+1032-U+1037 (6), the
# Myanmar sign virama and sign asat U+1039-U+103A (2), the Myanmar
# consonant signs medial wa and medial ha U+103D-U+103E (2), the Myanmar
# vowel signs vocalic l and ll U+1058-U+1059 (2), the Myanmar consonant
# signs mon medial U+105E-U+1060 (3), the Myanmar vowel signs
# U+1071-U+1074 (4), the Myanmar consonant sign shan medial wa U+1082,
# the Myanmar vowel signs shan U+1085-U+1086 (2), the Myanmar sign shan
# council emphatic tone U+108D, the Myanmar vowel sign aiton ai U+109D,
# the Ethiopic combining marks U+135D-U+135F (3), the Tagalog vowel
# signs and sign virama U+1712-U+1714 (3) and the Hanunoo vowel signs
# U+1732-U+1733 (2), from the Tibetan subjoined letter na U+0FA3 through
# the Hanunoo vowel sign u U+1733; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the accent or
# mark its label carries and merge distinct classes; 1,365 of the 1,965
# nonspacing combining marks that stay unchanged under NFKC remain
# unpinned.
# The next other numbers that stay unchanged under NFKC also stay: the
# remaining Mayan numerals 17 (U+1D2E3-U+1D2F3), counting rod unit and
# tens digits 18 (U+1D360-U+1D371), ideographic tally marks 5
# (U+1D372-U+1D376), tally marks 2 (U+1D377-U+1D378), Mende Kikakui
# digits 9 (U+1E8C7-U+1E8CF) and the first Indic Siyaq numbers 9
# (U+1EC71-U+1EC79), from the Mayan numeral three U+1D2E3 through the
# Indic Siyaq number nine U+1EC79; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the number its
# label carries and merge distinct classes; 119 of the 719 other numbers
# that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the Buhid vowel signs U+1752-U+1753 (2), the Tagbanwa vowel
# signs U+1772-U+1773 (2), the Khmer vowel inherent signs U+17B4-U+17B5
# (2), the Khmer vowel signs U+17B7-U+17BD (7), the Khmer sign nikahit
# U+17C6, the Khmer signs U+17C9-U+17D3 (11), the Khmer sign atthacan
# U+17DD, the Mongolian free variation selectors U+180B-U+180D (3) and
# U+180F, the Mongolian ali gali baluda and dagalga marks U+1885-U+1886
# (2) and U+18A9, the Limbu vowel signs U+1920-U+1922 (3) and
# U+1927-U+1928 (2), the Limbu small letter anusvara U+1932, the Limbu
# signs U+1939-U+193B (3), the Buginese vowel signs U+1A17-U+1A18 (2)
# and U+1A1B, the Tai Tham consonant sign medial la U+1A56, the Tai Tham
# sign mai kang lai U+1A58, the Tai Tham consonant signs U+1A59-U+1A5E
# (6), the Tai Tham sign sakot U+1A60, the Tai Tham vowel sign mai sat
# U+1A62 and the Tai Tham vowel signs U+1A65-U+1A69 (5), from the Buhid
# vowel sign i U+1752 through the Tai Tham vowel sign u U+1A69; the 60
# forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge
# distinct classes; 1,305 of the 1,965 nonspacing combining marks that
# stay unchanged under NFKC remain unpinned.
# The next other numbers that stay unchanged under NFKC also stay: the
# remaining Indic Siyaq numbers and marks 50 (U+1EC7A-U+1ECAB), the
# Indic Siyaq fractions 3 (U+1ECAD-U+1ECAF), the Indic Siyaq alternate
# numbers and lakh mark 4 (U+1ECB1-U+1ECB4) and the first Ottoman Siyaq
# numbers 3 (U+1ED01-U+1ED03), from the Indic Siyaq number ten U+1EC7A
# through the Ottoman Siyaq number three U+1ED03; the 60 forms none
# expand through NFKC and none are matched below, so folding one would
# erase the number its label carries and merge distinct classes; 59 of
# the 719 other numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the remaining Tai Tham vowel signs U+1A6A-U+1A6C (3) and
# U+1A73, the Tai Tham sign mai kang U+1A74, the Tai Tham tone signs
# U+1A75-U+1A79 (5), the Tai Tham sign ra haam U+1A7A, the Tai Tham sign
# mai sam U+1A7B, the Tai Tham sign khuen-lue karan U+1A7C, the Tai Tham
# combining cryptogrammic dot U+1A7F, the combining diacritical marks
# U+1AB0-U+1ABD (14) and U+1ABF-U+1ACE (16), the Balinese signs
# U+1B00-U+1B03 (4), the Balinese sign rerekan U+1B34, the Balinese
# vowel signs U+1B36-U+1B3A (5), the Balinese vowel sign la lenga
# U+1B3C, the Balinese vowel sign pepet U+1B42 and the Balinese musical
# symbol combining marks U+1B6B-U+1B6E (4), from the Tai Tham vowel sign
# uu U+1A6A through the Balinese musical symbol combining kempli U+1B6E;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the accent or mark its label carries and merge
# distinct classes; 1,245 of the 1,965 nonspacing combining marks that
# stay unchanged under NFKC remain unpinned.
# The last other numbers that stay unchanged under NFKC also stay: the
# remaining Ottoman Siyaq numbers 42 (U+1ED04-U+1ED2D), the Ottoman
# Siyaq alternate numbers 13 (U+1ED2F-U+1ED3B), the Ottoman Siyaq
# fractions 2 (U+1ED3C-U+1ED3D) and the dingbat circled sans-serif digit
# zero and negative circled sans-serif digit zero 2 (U+1F10B-U+1F10C),
# from the Ottoman Siyaq number four U+1ED04 through the dingbat
# negative circled sans-serif digit zero U+1F10C; the 59 forms none
# expand through NFKC and none are matched below, so folding one would
# erase the number its label carries and merge distinct classes; 0 of
# the 719 other numbers that stay unchanged under NFKC remain unpinned,
# so the other-number lane is exhausted.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining Balinese musical symbol combining marks
# U+1B6F-U+1B73 (5), the Sundanese signs U+1B80-U+1B81 (2), the Sundanese
# consonant and vowel signs U+1BA2-U+1BA5 (4) and U+1BA8-U+1BA9 (2), the
# Sundanese sign virama and consonant signs U+1BAB-U+1BAD (3), the Batak
# sign tompi U+1BE6, the Batak vowel signs U+1BE8-U+1BE9 (2), the Batak
# vowel sign karo o U+1BED, the Batak vowel and consonant signs
# U+1BEF-U+1BF1 (3), the Lepcha vowel and consonant signs U+1C2C-U+1C33
# (8), the Lepcha signs ran and nukta U+1C36-U+1C37 (2), the Vedic tones
# U+1CD0-U+1CD2 (3), the Vedic signs and tones U+1CD4-U+1CE0 (13) and
# U+1CE2-U+1CE8 (7), the Vedic sign tiryak U+1CED, the Vedic tone candra
# above U+1CF4 and the Vedic tones ring above and double ring above
# U+1CF8-U+1CF9 (2), from the Balinese musical symbol combining jegogan
# U+1B6F through the Vedic tone double ring above U+1CF9; the 60 forms
# none expand through NFKC and none are matched below, so folding one
# would erase the accent or mark its label carries and merge distinct
# classes; 1,185 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The first decimal numbers that stay unchanged under NFKC also stay: the
# digit zero through nine U+0030-U+0039 (10), the Arabic-Indic digits
# U+0660-U+0669 (10), the extended Arabic-Indic digits U+06F0-U+06F9 (10),
# the Nko digits U+07C0-U+07C9 (10), the Devanagari digits U+0966-U+096F
# (10) and the Bengali digits U+09E6-U+09EF (10), from the digit zero
# U+0030 through the Bengali digit nine U+09EF; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# digit its label carries and merge distinct classes; 550 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the combining diacritical marks supplement U+1DC0-U+1DFB (60),
# from the combining dotted grave accent U+1DC0 through the combining
# deletion mark U+1DFB; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the accent or mark its
# label carries and merge distinct classes; 1,125 of the 1,965
# nonspacing combining marks that stay unchanged under NFKC remain
# unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Gurmukhi digits U+0A66-U+0A6F (10), the Gujarati digits U+0AE6-U+0AEF
# (10), the Oriya digits U+0B66-U+0B6F (10), the Tamil digits
# U+0BE6-U+0BEF (10), the Telugu digits U+0C66-U+0C6F (10) and the
# Kannada digits U+0CE6-U+0CEF (10), from the Gurmukhi digit zero U+0A66
# through the Kannada digit nine U+0CEF; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# digit its label carries and merge distinct classes; 490 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC
# also stay: the remaining combining diacritical marks supplement
# U+1DFC-U+1DFF (4), the combining marks for symbols U+20D0-U+20DC (13),
# the combining left right arrow above U+20E1, the combining marks for
# symbols U+20E5-U+20F0 (12), the Coptic combining marks U+2CEF-U+2CF1
# (3), the Tifinagh consonant joiner U+2D7F and the combining Cyrillic
# letters U+2DE0-U+2DF9 (26), from the combining double inverted breve
# below U+1DFC through the combining Cyrillic letter monograph uk
# U+2DF9; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the accent or mark its label carries
# and merge distinct classes; 1,065 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Malayalam digits U+0D66-U+0D6F (10), the Sinhala Lith digits
# U+0DE6-U+0DEF (10), the Thai digits U+0E50-U+0E59 (10), the Lao digits
# U+0ED0-U+0ED9 (10), the Tibetan digits U+0F20-U+0F29 (10) and the
# Myanmar digits U+1040-U+1049 (10), from the Malayalam digit zero
# U+0D66 through the Myanmar digit nine U+1049; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase
# the digit its label carries and merge distinct classes; 430 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining combining Cyrillic letters U+2DFA-U+2DFF (6), the
# ideographic tone marks U+302A-U+302D (4), the combining katakana-hiragana
# sound marks U+3099-U+309A (2), the combining Cyrillic vzmet U+A66F, the
# combining Cyrillic letters U+A674-U+A67D (10), the combining Cyrillic
# kavyka and payerok U+A69E-U+A69F (2), the Bamum combining marks
# U+A6F0-U+A6F1 (2), the Syloti Nagri sign dvisvara U+A802, sign hasanta
# U+A806, sign anusvara U+A80B, vowel signs U+A825-U+A826 (2) and sign
# alternate hasanta U+A82C, the Saurashtra sign virama and candrabindu
# U+A8C4-U+A8C5 (2), the combining Devanagari digits and letters
# U+A8E0-U+A8F1 (18), the Devanagari vowel sign ay U+A8FF and the Kayah Li
# vowels and tone U+A926-U+A92B (6), from the combining Cyrillic letter yat
# U+2DFA through the Kayah Li tone plophu U+A92B; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# accent or mark its label carries and merge distinct classes; 1,005 of the
# 1,965 nonspacing combining marks that stay unchanged under NFKC remain
# unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Myanmar Shan digits U+1090-U+1099 (10), the Khmer digits U+17E0-U+17E9
# (10), the Mongolian digits U+1810-U+1819 (10), the Limbu digits
# U+1946-U+194F (10), the New Tai Lue digits U+19D0-U+19D9 (10) and the Tai
# Tham Hora digits U+1A80-U+1A89 (10), from the Myanmar Shan digit zero
# U+1090 through the Tai Tham Hora digit nine U+1A89; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the digit its label carries and merge distinct classes; 370 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining Kayah Li tones U+A92C-U+A92D (2), the Rejang vowel and
# consonant signs U+A947-U+A951 (11), the Javanese signs U+A980-U+A982 (3),
# sign cecak telu U+A9B3, vowel signs U+A9B6-U+A9B9 (4) and vowel sign pepet
# and consonant sign keret U+A9BC-U+A9BD (2), the Myanmar sign Shan saw
# U+A9E5, the Cham vowel signs U+AA29-U+AA2E (6) and U+AA31-U+AA32 (2),
# consonant signs U+AA35-U+AA36 (2), consonant sign final ng U+AA43 and
# final m U+AA4C, the Myanmar sign Tai Laing tone-2 U+AA7C, the Tai Viet mai
# kang U+AAB0, vowels U+AAB2-U+AAB4 (3), mai khit and vowel ia U+AAB7-U+AAB8
# (2), vowel am and tone mai ek U+AABE-U+AABF (2) and tone mai tho U+AAC1,
# the Meetei Mayek vowel signs U+AAEC-U+AAED (2), virama U+AAF6, vowel sign
# anap U+ABE5, vowel sign unap U+ABE8 and apun iyek U+ABED, the Hebrew point
# Judeo-Spanish varika U+FB1E and the variation selectors U+FE00-U+FE06 (7),
# from the Kayah Li tone calya U+A92C through the variation selector-7
# U+FE06; the 60 forms none expand through NFKC and none are matched below,
# so folding one would erase the accent or mark its label carries and merge
# distinct classes; 945 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the Tai
# Tham Tham digits U+1A90-U+1A99 (10), the Balinese digits U+1B50-U+1B59
# (10), the Sundanese digits U+1BB0-U+1BB9 (10), the Lepcha digits
# U+1C40-U+1C49 (10), the Ol Chiki digits U+1C50-U+1C59 (10) and the Vai
# digits U+A620-U+A629 (10), from the Tai Tham Tham digit zero U+1A90
# through the Vai digit nine U+A629; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the digit its label
# carries and merge distinct classes; 310 of the 610 decimal numbers that
# stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining variation selectors U+FE07-U+FE0F (9), the combining
# ligature, tilde, macron and Cyrillic titlo halves U+FE20-U+FE2F (16), the
# Phaistos disc sign combining oblique stroke U+101FD, the Coptic epact
# thousands mark U+102E0, the combining Old Permic letters U+10376-U+1037A
# (5), the Kharoshthi vowel signs U+10A01-U+10A03 (3) and U+10A05-U+10A06
# (2), vowel length mark and signs U+10A0C-U+10A0F (4), sign bar above,
# cauda and dot below U+10A38-U+10A3A (3) and virama U+10A3F, the Manichaean
# abbreviation marks U+10AE5-U+10AE6 (2), the Hanifi Rohingya signs
# U+10D24-U+10D27 (4), the Yezidi combining hamza and madda marks
# U+10EAB-U+10EAC (2), the Arabic small low words U+10EFD-U+10EFF (3) and
# the Sogdian combining dots U+10F46-U+10F49 (4), from the variation
# selector-8 U+FE07 through the Sogdian combining two dots above U+10F49;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the accent or mark its label carries and merge
# distinct classes; 885 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Saurashtra digits U+A8D0-U+A8D9 (10), the Kayah Li digits U+A900-U+A909
# (10), the Javanese digits U+A9D0-U+A9D9 (10), the Myanmar Tai Laing digits
# U+A9F0-U+A9F9 (10), the Cham digits U+AA50-U+AA59 (10) and the Meetei
# Mayek digits U+ABF0-U+ABF9 (10), from the Saurashtra digit zero U+A8D0
# through the Meetei Mayek digit nine U+ABF9; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# digit its label carries and merge distinct classes; 250 of the 610 decimal
# numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining Sogdian combining marks U+10F4A-U+10F50 (7), the Old
# Uyghur combining dots U+10F82-U+10F85 (4), the Brahmi sign anusvara
# U+11001, vowel signs and virama U+11038-U+11046 (15), sign old Tamil
# virama U+11070, vowel signs old Tamil short e and o U+11073-U+11074 (2),
# number joiner and the Kaithi candrabindu and anusvara U+1107F-U+11081 (3),
# Kaithi vowel signs U+110B3-U+110B6 (4), virama and nukta U+110B9-U+110BA
# (2) and vowel sign vocalic r U+110C2, the Chakma candrabindu, anusvara and
# visarga U+11100-U+11102 (3), vowel signs U+11127-U+1112B (5) and
# U+1112D-U+11134 (8), the Mahajani sign nukta U+11173, the Sharada
# candrabindu and anusvara U+11180-U+11181 (2) and vowel sign u U+111B6,
# from the Sogdian combining curve above U+10F4A through the Sharada vowel
# sign u U+111B6; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the accent or mark its label carries and
# merge distinct classes; 825 of the 1,965 nonspacing combining marks that
# stay unchanged under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Osmanya digits U+104A0-U+104A9 (10), the Hanifi Rohingya digits
# U+10D30-U+10D39 (10), the Brahmi digits U+11066-U+1106F (10), the Sora
# Sompeng digits U+110F0-U+110F9 (10), the Chakma digits U+11136-U+1113F
# (10) and the Sharada digits U+111D0-U+111D9 (10), from the Osmanya digit
# zero U+104A0 through the Sharada digit nine U+111D9; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the digit its label carries and merge distinct classes; 190 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the remaining Sharada vowel signs U+111B7-U+111BE (8), sandhi mark,
# nukta, vowel modifier mark and extra short vowel mark U+111C9-U+111CC (4)
# and sign inverted candrabindu U+111CF, the Khojki vowel signs
# U+1122F-U+11231 (3), sign anusvara U+11234, nukta and shadda
# U+11236-U+11237 (2), sign sukun U+1123E and vowel sign vocalic r U+11241,
# the Khudawadi sign anusvara U+112DF, vowel signs U+112E3-U+112E8 (6) and
# nukta and virama U+112E9-U+112EA (2), the Grantha sign combining anusvara
# above and sign candrabindu U+11300-U+11301 (2), combining bindu below
# U+1133B, sign nukta U+1133C, vowel sign ii U+11340, combining digits
# U+11366-U+1136C (7) and combining letters U+11370-U+11374 (5), and the
# Newa vowel signs U+11438-U+1143F (8), virama, candrabindu and anusvara
# U+11442-U+11444 (3), sign nukta U+11446 and sandhi mark U+1145E, from the
# Sharada vowel sign uu U+111B7 through the Newa sandhi mark U+1145E; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the accent or mark its label carries and merge distinct
# classes; 765 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the
# Khudawadi digits U+112F0-U+112F9 (10), the Newa digits U+11450-U+11459
# (10), the Tirhuta digits U+114D0-U+114D9 (10), the Modi digits
# U+11650-U+11659 (10), the Takri digits U+116C0-U+116C9 (10) and the Ahom
# digits U+11730-U+11739 (10), from the Khudawadi digit zero U+112F0 through
# the Ahom digit nine U+11739; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the digit its label
# carries and merge distinct classes; 130 of the 610 decimal numbers that
# stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also stay:
# the Tirhuta vowel signs U+114B3-U+114B8 (6), vowel sign short e U+114BA, sign
# candrabindu and anusvara U+114BF-U+114C0 (2) and sign virama and nukta
# U+114C2-U+114C3 (2), the Siddham vowel signs U+115B2-U+115B5 (4), sign
# candrabindu and anusvara U+115BC-U+115BD (2), sign virama and nukta
# U+115BF-U+115C0 (2) and vowel signs alternate u and uu U+115DC-U+115DD (2),
# the Modi vowel signs U+11633-U+1163A (8), sign anusvara U+1163D, sign virama
# U+1163F and sign ardhacandra U+11640, the Takri sign anusvara U+116AB, vowel
# sign aa U+116AD, vowel signs U+116B0-U+116B5 (6) and sign nukta U+116B7, the
# Ahom consonant signs medial la, ra and ligating ra U+1171D-U+1171F (3), vowel
# signs U+11722-U+11725 (4), vowel signs aw, o, ai and am U+11727-U+1172A (4)
# and sign killer U+1172B, and the Dogra vowel signs U+1182F-U+11835 (7), from
# the Tirhuta vowel sign u U+114B3 through the Dogra vowel sign o U+11835; the
# 60 forms none expand through NFKC and none are matched below, so folding one
# would erase the accent or mark its label carries and merge distinct classes;
# 705 of the 1,965 nonspacing combining marks that stay unchanged under NFKC
# remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the Warang
# Citi digits U+118E0-U+118E9 (10), the Dives Akuru digits U+11950-U+11959
# (10), the Bhaiksuki digits U+11C50-U+11C59 (10), the Masaram Gondi digits
# U+11D50-U+11D59 (10), the Gunjala Gondi digits U+11DA0-U+11DA9 (10) and the
# Kawi digits U+11F50-U+11F59 (10), from the Warang Citi digit zero U+118E0
# through the Kawi digit nine U+11F59; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the digit its label
# carries and merge distinct classes; 70 of the 610 decimal numbers that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the Dogra vowel sign au U+11836, sign anusvara U+11837 and sign
# virama and nukta U+11839-U+1183A (2), the Dives Akuru sign anusvara and
# candrabindu U+1193B-U+1193C (2), virama U+1193E and sign nukta U+11943,
# the Nandinagari vowel signs u, uu, vocalic r and vocalic rr
# U+119D4-U+119D7 (4), vowel signs e and ai U+119DA-U+119DB (2) and sign
# virama U+119E0, the Zanabazar Square vowel signs U+11A01-U+11A0A (10),
# final consonant mark U+11A33, sign virama U+11A34, sign candrabindu,
# candrabindu with ornament, candra with ornament and anusvara
# U+11A35-U+11A38 (4), cluster-final letters ya, ra, la and va
# U+11A3B-U+11A3E (4) and subjoiner U+11A47, and the Soyombo vowel signs i,
# ue, u, e, o and oe U+11A51-U+11A56 (6), vowel signs vocalic r and l and
# vowel length mark U+11A59-U+11A5B (3), final consonant signs
# U+11A8A-U+11A95 (12), sign anusvara U+11A96, gemination mark U+11A98 and
# subjoiner U+11A99, from the Dogra vowel sign au U+11836 through the
# Soyombo subjoiner U+11A99; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the accent or mark its label
# carries and merge distinct classes; 645 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next decimal numbers that stay unchanged under NFKC also stay: the Mro
# digits U+16A60-U+16A69 (10), the Tangsa digits U+16AC0-U+16AC9 (10), the
# Pahawh Hmong digits U+16B50-U+16B59 (10), the Nyiakeng Puachue Hmong
# digits U+1E140-U+1E149 (10), the Wancho digits U+1E2F0-U+1E2F9 (10) and
# the Nag Mundari digits U+1E4F0-U+1E4F9 (10), from the Mro digit zero
# U+16A60 through the Nag Mundari digit nine U+1E4F9; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the digit its label carries and merge distinct classes; 10 of the 610
# decimal numbers that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the Bhaiksuki vowel signs U+11C30-U+11C36 (7), vowel signs e, ai, o
# and au U+11C38-U+11C3B (4), sign candrabindu and anusvara U+11C3C-U+11C3D
# (2) and sign virama U+11C3F, the Marchen subjoined letters U+11C92-U+11CA7
# (22), subjoined letters ra, la, sha, sa, ha and a U+11CAA-U+11CAF (6),
# vowel sign aa U+11CB0, vowel signs u and e U+11CB2-U+11CB3 (2) and sign
# anusvara and candrabindu U+11CB5-U+11CB6 (2), and the Masaram Gondi vowel
# signs U+11D31-U+11D36 (6), vowel sign e U+11D3A, vowel signs ai and o
# U+11D3C-U+11D3D (2), vowel sign au U+11D3F and sign anusvara, visarga and
# nukta U+11D40-U+11D42 (3), from the Bhaiksuki vowel sign i U+11C30 through
# the Masaram Gondi sign nukta U+11D42; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the accent or
# mark its label carries and merge distinct classes; 585 of the 1,965
# nonspacing combining marks that stay unchanged under NFKC remain unpinned.
# The final decimal numbers that stay unchanged under NFKC also stay: the
# Adlam digits U+1E950-U+1E959 (10), from the Adlam digit zero U+1E950
# through the Adlam digit nine U+1E959; the 10 forms none expand through
# NFKC and none are matched below, so folding one would erase the digit its
# label carries and merge distinct classes; 0 of the 610 decimal numbers
# that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the Masaram Gondi sign candra, halanta and virama U+11D43-U+11D45
# (3) and ra-kara U+11D47, the Gunjala Gondi vowel signs ee and ai
# U+11D90-U+11D91 (2), sign anusvara U+11D95 and virama U+11D97, the Makasar
# vowel signs i and u U+11EF3-U+11EF4 (2), the Kawi sign candrabindu and
# anusvara U+11F00-U+11F01 (2), vowel signs U+11F36-U+11F3A (5), vowel sign
# eu U+11F40 and conjoiner U+11F42, the Egyptian hieroglyph mirror
# horizontally U+13440 and modifier marks U+13447-U+13455 (15), the Bassa
# Vah combining tones U+16AF0-U+16AF4 (5), the Pahawh Hmong marks
# U+16B30-U+16B36 (7), the Miao sign consonant modifier bar U+16F4F and
# tones U+16F8F-U+16F92 (4), the Khitan small script filler U+16FE4, the
# Duployan thick letter selector and double mark U+1BC9D-U+1BC9E (2) and the
# Znamenny combining marks U+1CF00-U+1CF04 (5), from the Masaram Gondi sign
# candra U+11D43 through the Znamenny combining mark gorazdo nizko on left
# U+1CF04; the 60 forms none expand through NFKC and none are matched below,
# so folding one would erase the accent or mark its label carries and merge
# distinct classes; 525 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The first modifier letters that stay unchanged under NFKC also stay: the
# modifier letter double prime U+02BA, right and left half rings and glottal
# stops U+02BE-U+02C1 (4), the modifier accents and tones U+02C6-U+02D1
# (12), modifier letter voicing U+02EC and double apostrophe U+02EE, the
# Armenian modifier letter left half ring U+0559, the Arabic tatweel U+0640
# and small waw and yeh U+06E5-U+06E6 (2), the Nko tone apostrophes
# U+07F4-U+07F5 (2) and lajanyalan U+07FA, the Samaritan modifier letters
# U+081A, U+0824 and U+0828, the Arabic small farsi yeh U+08C9, the
# Devanagari sign high spacing dot U+0971, the Thai maiyamok U+0E46, the Lao
# ko la U+0EC6, the Khmer sign lek too U+17D7, the Mongolian todo long vowel
# sign U+1843, the Tai Tham sign mai yamok U+1AA7, the Ol Chiki mu ttuddag
# forms U+1C78-U+1C7D (6), the modifier letters U+1D2F, U+1D3B and U+1D4E,
# the ideographic iteration mark U+3005, the vertical kana repeat marks
# U+3031-U+3035 (5), the vertical ideographic iteration mark U+303B, the
# hiragana iteration marks U+309D-U+309E (2), the katakana-hiragana
# prolonged sound mark and katakana iteration marks U+30FC-U+30FE (3), the
# Yi syllable wu U+A015 and the Lisu letter tones mya ti and na po
# U+A4F8-U+A4F9 (2), from the modifier letter double prime U+02BA through
# the Lisu letter tone na po U+A4F9; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 65 of the 125 modifier letters
# that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the Znamenny combining marks U+1CF05-U+1CF2D (41), tonal range marks
# U+1CF30-U+1CF32 (3) and marks U+1CF33-U+1CF3D (11), attaching vertical
# omet U+1CF3E, curved omet U+1CF3F, kryzh U+1CF40, lower tonal range
# indicator U+1CF41 and priznak modifier level-2 U+1CF42, from the Znamenny
# combining mark sredne on left U+1CF05 through the Znamenny priznak
# modifier level-2 U+1CF42; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the accent or mark its label
# carries and merge distinct classes; 465 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The next modifier letters that stay unchanged under NFKC also stay: the
# Lisu letter tones mya cya, mya bo, mya na and mya jeu U+A4FA-U+A4FD (4),
# the Vai syllable lengthener U+A60C, the Cyrillic payerok U+A67F, the
# modifier letters U+A717-U+A71F (9), modifier letter low circumflex accent
# U+A788, the Javanese pangrangkep U+A9CF, the Myanmar modifier letter Shan
# reduplication U+A9E6 and Khamti reduplication U+AA70, the Tai Viet symbol
# sam U+AADD, the Meetei Mayek syllable and word repetition marks
# U+AAF3-U+AAF4 (2), the modifier letter small capital aa U+10780, the
# Pahawh Hmong signs U+16B40-U+16B43 (4), the Miao letter tones
# U+16F93-U+16F9F (13), the Tangut iteration mark U+16FE0, Nushu iteration
# mark U+16FE1 and Old Chinese iteration mark U+16FE3, the Katakana letter
# Minnan tones U+1AFF0-U+1AFF3 (4), U+1AFF5-U+1AFFB (7) and U+1AFFD-U+1AFFE
# (2) and the Nyiakeng Puachue Hmong signs for person, thing, location and
# animal U+1E137-U+1E13A (4), from the Lisu letter tone mya cya U+A4FA
# through the Nyiakeng Puachue Hmong sign for animal U+1E13A; the 60 forms
# none expand through NFKC and none are matched below, so folding one would
# erase the letter its label carries and merge distinct classes; 5 of the
# 125 modifier letters that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the Znamenny priznak modifiers level-3, direction flip, kryzh and
# rog U+1CF43-U+1CF46 (4), the musical symbol combining tremolo-1, tremolo-2
# and tremolo-3 U+1D167-U+1D169 (3), accent, staccato, tenuto,
# staccatissimo, marcato, marcato-staccato, accent-staccato and loure
# U+1D17B-U+1D182 (8), doit, rip, flip, smear, bend, double tongue and
# triple tongue U+1D185-U+1D18B (7) and down bow, up bow, harmonic and snap
# pizzicato U+1D1AA-U+1D1AD (4), the combining Greek musical triseme,
# tetraseme and pentaseme U+1D242-U+1D244 (3) and the SignWriting head,
# face, eyebrow, forehead, eye and eyelash marks U+1DA00-U+1DA1E (31), from
# the Znamenny priznak modifier level-3 U+1CF43 through the SignWriting
# eyelashes up U+1DA1E; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the accent or mark its label
# carries and merge distinct classes; 405 of the 1,965 nonspacing combining
# marks that stay unchanged under NFKC remain unpinned.
# The final modifier letters and the first other letters that stay unchanged
# under NFKC also stay: the final modifier letters that stay unchanged under
# NFKC: the Nyiakeng Puachue Hmong sign for invertebrate U+1E13B, sign xw xw
# U+1E13C and syllable lengthener U+1E13D, the Nag Mundari sign ojod U+1E4EB
# and the Adlam nasalization mark U+1E94B, from the Nyiakeng Puachue Hmong
# sign for invertebrate U+1E13B through the Adlam nasalization mark U+1E94B,
# together with the first other letters that stay unchanged under NFKC: the
# Latin letter two with stroke U+01BB, dental, lateral, alveolar and
# retroflex clicks U+01C0-U+01C3 (4) and glottal stop U+0294, the Hebrew
# letters U+05D0-U+05EA (27), yod triangle U+05EF and ligatures
# U+05F0-U+05F2 (3) and the Arabic letters U+0620-U+0631 (18), from the
# Latin letter two with stroke U+01BB through the Arabic letter reh U+0631;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 0 of the 125 modifier letters that stay unchanged under NFKC
# remain unpinned and 129,398 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the SignWriting eyelashes down and fluttering U+1DA1F-U+1DA20 (2),
# eyegaze marks U+1DA21-U+1DA29 (9), cheek marks U+1DA2A-U+1DA2F (6), ears
# U+1DA30, nose marks U+1DA31-U+1DA34 (4), air blowing out and sucking in
# U+1DA35-U+1DA36 (2), mouth, lip and mouth-wrinkle marks U+1DA3B-U+1DA58
# (30) and tongue marks U+1DA59-U+1DA5E (6), from the SignWriting eyelashes
# down U+1DA1F through the SignWriting tongue moves against cheek U+1DA5E;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the accent or mark its label carries and merge
# distinct classes; 345 of the 1,965 nonspacing combining marks that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Arabic letters zain through farsi yeh with three dots above U+0632-U+063F
# (14), feh through yeh U+0641-U+064A (10), dotless beh and dotless qaf
# U+066E-U+066F (2), alef wasla through high hamza U+0671-U+0674 (4) and
# tteh through reh with dot below and small tah U+0679-U+0696 (30), from the
# Arabic letter zain U+0632 through the Arabic letter reh with dot below and
# small tah U+0696; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 129,338 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the SignWriting tongue centre sticking out and inside mouth marks
# U+1DA5F-U+1DA60 (2), teeth marks U+1DA61-U+1DA67 (7), jaw movement marks
# U+1DA68-U+1DA69 (2), neck, hair and excitement U+1DA6A-U+1DA6C (3), upper
# body tilting from hip joints U+1DA75, location head neck U+1DA84, fill
# modifiers U+1DA9B-U+1DA9F (5), rotation modifiers U+1DAA1-U+1DAAF (15) and
# the combining Glagolitic letters azu through zhivete U+1E000-U+1E006 (7) and
# zemlja through heru U+1E008-U+1E018 (17), from the SignWriting tongue centre
# sticking out U+1DA5F through the combining Glagolitic letter heru U+1E018;
# the 60 forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge distinct
# classes; 285 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Arabic
# letters reh with two dots above through yeh barree U+0697-U+06D2 (60), from
# the Arabic letter reh with two dots above U+0697 through the Arabic letter
# yeh barree U+06D2; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 129,278 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: the combining Glagolitic letters shta through yati U+1E01B-U+1E021
# (7), yu and small yus U+1E023-U+1E024 (2) and yo through fita
# U+1E026-U+1E02A (5), the combining Cyrillic small letter
# Byelorussian-Ukrainian i U+1E08F, the Nyiakeng Puachue Hmong tones
# U+1E130-U+1E136 (7), the Toto sign rising tone U+1E2AE, the Wancho tone
# marks U+1E2EC-U+1E2EF (4), the Nag Mundari signs muhor through sutuh
# U+1E4EC-U+1E4EF (4), the Mende Kikakui combining number marks
# U+1E8D0-U+1E8D6 (7), the Adlam lengtheners, gemination mark, hamza,
# consonant modifiers and nukta U+1E944-U+1E94A (7) and variation selectors
# 17 through 31 U+E0100-U+E010E (15), from the combining Glagolitic letter
# shta U+1E01B through variation selector-31 U+E010E; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the accent or mark its label carries and merge distinct classes; 225 of
# the 1,965 nonspacing combining marks that stay unchanged under NFKC remain
# unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Arabic letters yeh barree with hamza above U+06D3 and ae U+06D5, dal and
# reh with inverted v U+06EE-U+06EF (2), sheen, dad and ghain with dot below
# U+06FA-U+06FC (3) and heh with inverted v U+06FF, the Syriac letters alaph
# U+0710 and beth through Persian dhalath U+0712-U+072F (30), the Syriac
# Sogdian letters zhain, khaph and fe U+074D-U+074F (3) and the Arabic
# letters beh with three dots horizontally below through feh with three dots
# pointing upwards below U+0750-U+0761 (18), from the Arabic letter yeh
# barree with hamza above U+06D3 through the Arabic letter feh with three
# dots pointing upwards below U+0761; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 129,218 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: variation selectors 32 through 91 U+E010F-U+E014A (60), from
# variation selector-32 U+E010F through variation selector-91 U+E014A; the
# 60 forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge distinct
# classes; 165 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Arabic letters keheh with dot above through kaf with two dots above
# U+0762-U+077F (30) and the Thaana letters haa through sheenu U+0780-U+079D
# (30), from the Arabic letter keheh with dot above U+0762 through the
# Thaana letter sheenu U+079D; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 129,158 of the 129,453 other letters
# that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: variation selectors 92 through 151 U+E014B-U+E0186 (60), from
# variation selector-92 U+E014B through variation selector-151 U+E0186; the
# 60 forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge distinct
# classes; 105 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Thaana letters saadhu through waavu U+079E-U+07A5 (8) and naa U+07B1, the
# NKo letters a through jona ra U+07CA-U+07EA (33) and the Samaritan letters
# alaf through tsaadiy U+0800-U+0811 (18), from the Thaana letter saadhu U+079E
# through the Samaritan letter tsaadiy U+0811; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 129,098 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next nonspacing combining marks that stay unchanged under NFKC also
# stay: variation selectors 152 through 211 U+E0187-U+E01C2 (60), from
# variation selector-152 U+E0187 through variation selector-211 U+E01C2; the
# 60 forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge distinct
# classes; 45 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Samaritan letters quf through taaf U+0812-U+0815 (4), the Mandaic letters
# halqa through ain U+0840-U+0858 (25), the Syriac letters Malayalam nga
# through Malayalam ssa U+0860-U+086A (11) and the Arabic alef with attached
# fatha through tatweel with overstruck hamza forms U+0870-U+0883 (20), from
# the Samaritan letter quf U+0812 through the Arabic tatweel with overstruck
# hamza U+0883; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and merge
# distinct classes; 129,038 of the 129,453 other letters that stay unchanged
# under NFKC remain unpinned.
# The final nonspacing combining marks that stay unchanged under NFKC also
# stay: variation selectors 212 through 256 U+E01C3-U+E01EF (45), from
# variation selector-212 U+E01C3 through variation selector-256 U+E01EF; the
# 45 forms none expand through NFKC and none are matched below, so folding
# one would erase the accent or mark its label carries and merge distinct
# classes; 0 of the 1,965 nonspacing combining marks that stay unchanged
# under NFKC remain unpinned, so the category is exhausted.
# The next other letters that stay unchanged under NFKC also stay: the
# Arabic tatweel with overstruck waw through baseline round dot forms
# U+0884-U+0887 (4), the Arabic letter noon with inverted small v through
# vertical tail forms U+0889-U+088E (6), the Arabic letters beh with small v
# below through graf U+08A0-U+08C8 (41) and the Devanagari letters short a
# through cha U+0904-U+091B (24), from the Arabic tatweel with overstruck
# waw U+0884 through the Devanagari letter cha U+091B; the 75 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the letter its label carries and merge distinct classes; 128,963 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Devanagari letters ja through ha U+091C-U+0939 (30), the Devanagari sign
# avagraha U+093D, the Devanagari om U+0950, the Devanagari letters vocalic
# rr through vocalic ll U+0960-U+0961 (2), the Devanagari letters candra a
# through bba U+0972-U+097F (14), the Bengali anji U+0980, the Bengali
# letters a through vocalic l U+0985-U+098C (8), the Bengali letters e
# through ai U+098F-U+0990 (2) and the Bengali letter o U+0993, from the
# Devanagari letter ja U+091C through the Bengali letter o U+0993; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes;
# 128,903 of the 129,453 other letters that stay unchanged under NFKC remain
# unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Bengali letters au through na U+0994-U+09A8 (21), the Bengali letters pa
# through ra U+09AA-U+09B0 (7), the Bengali letter la U+09B2, the Bengali
# letters sha through ha U+09B6-U+09B9 (4), the Bengali sign avagraha
# U+09BD, the Bengali letter khanda ta U+09CE, the Bengali letters vocalic
# rr through vocalic ll U+09E0-U+09E1 (2), the Bengali letters ra with
# middle diagonal through ra with lower diagonal U+09F0-U+09F1 (2), the
# Bengali letter vedic anusvara U+09FC, the Gurmukhi letters a through uu
# U+0A05-U+0A0A (6), the Gurmukhi letters ee through ai U+0A0F-U+0A10 (2)
# and the Gurmukhi letters oo through nya U+0A13-U+0A1E (12), from the
# Bengali letter au U+0994 through the Gurmukhi letter nya U+0A1E; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes;
# 128,843 of the 129,453 other letters that stay unchanged under NFKC remain
# unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Gurmukhi letters tta through na U+0A1F-U+0A28 (10), the Gurmukhi
# letters pa through ra U+0A2A-U+0A30 (7), the Gurmukhi letter la
# U+0A32, the Gurmukhi letter va U+0A35, the Gurmukhi letters sa
# through ha U+0A38-U+0A39 (2), the Gurmukhi letter rra U+0A5C, the
# Gurmukhi iri through ek onkar forms U+0A72-U+0A74 (3), the Gujarati
# letters a through vowel candra e U+0A85-U+0A8D (9), the Gujarati
# letters e through vowel candra o U+0A8F-U+0A91 (3), the Gujarati
# letters o through na U+0A93-U+0AA8 (22) and the Gujarati letter pa
# U+0AAA, from the Gurmukhi letter tta U+0A1F through the Gujarati
# letter pa U+0AAA; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 128,783 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Gujarati letters pha through ra U+0AAB-U+0AB0 (6), the Gujarati
# letters la through lla U+0AB2-U+0AB3 (2), the Gujarati letters va
# through ha U+0AB5-U+0AB9 (5), the Gujarati sign avagraha U+0ABD, the
# Gujarati om U+0AD0, the Gujarati letters vocalic rr through vocalic
# ll U+0AE0-U+0AE1 (2), the Gujarati letter zha U+0AF9, the Oriya
# letters a through vocalic l U+0B05-U+0B0C (8), the Oriya letters e
# through ai U+0B0F-U+0B10 (2), the Oriya letters o through na
# U+0B13-U+0B28 (22), the Oriya letters pa through ra U+0B2A-U+0B30
# (7), the Oriya letters la through lla U+0B32-U+0B33 (2) and the
# Oriya letter va U+0B35, from the Gujarati letter pha U+0AAB through
# the Oriya letter va U+0B35; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter
# its label carries and merge distinct classes; 128,723 of the 129,453
# other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Oriya letters sha through ha U+0B36-U+0B39 (4), the Oriya sign
# avagraha U+0B3D, the Oriya letters yya through vocalic ll
# U+0B5F-U+0B61 (3), the Oriya letter wa U+0B71, the Tamil sign
# visarga U+0B83, the Tamil letters a through uu U+0B85-U+0B8A (6),
# the Tamil letters e through ai U+0B8E-U+0B90 (3), the Tamil letters
# o through ka U+0B92-U+0B95 (4), the Tamil letters nga through ca
# U+0B99-U+0B9A (2), the Tamil letter ja U+0B9C, the Tamil letters nya
# through tta U+0B9E-U+0B9F (2), the Tamil letters nna through ta
# U+0BA3-U+0BA4 (2), the Tamil letters na through pa U+0BA8-U+0BAA
# (3), the Tamil letters ma through ha U+0BAE-U+0BB9 (12), the Tamil
# om U+0BD0, the Telugu letters a through vocalic l U+0C05-U+0C0C (8),
# the Telugu letters e through ai U+0C0E-U+0C10 (3) and the Telugu
# letters o through au U+0C12-U+0C14 (3), from the Oriya letter sha
# U+0B36 through the Telugu letter au U+0C14; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase
# the letter its label carries and merge distinct classes; 128,663 of
# the 129,453 other letters that stay unchanged under NFKC remain
# unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Telugu letters ka through na U+0C15-U+0C28 (20), the Telugu letters
# pa through ha U+0C2A-U+0C39 (16), the Telugu sign avagraha U+0C3D,
# the Telugu letters tsa through rrra U+0C58-U+0C5A (3), the Telugu
# letter nakaara pollu U+0C5D, the Telugu letters vocalic rr through
# vocalic ll U+0C60-U+0C61 (2), the Kannada sign spacing candrabindu
# U+0C80, the Kannada letters a through vocalic l U+0C85-U+0C8C (8),
# the Kannada letters e through ai U+0C8E-U+0C90 (3) and the Kannada
# letters o through kha U+0C92-U+0C96 (5), from the Telugu letter ka
# U+0C15 through the Kannada letter kha U+0C96; the 60 forms none
# expand through NFKC and none are matched below, so folding one would
# erase the letter its label carries and merge distinct classes;
# 128,603 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Kannada letters ga through na U+0C97-U+0CA8 (18), the Kannada letters
# pa through lla U+0CAA-U+0CB3 (10), the Kannada letters va through ha
# U+0CB5-U+0CB9 (5), the Kannada sign avagraha U+0CBD, the Kannada
# letters nakaara pollu through fa U+0CDD-U+0CDE (2), the Kannada
# letters vocalic rr through vocalic ll U+0CE0-U+0CE1 (2), the Kannada
# signs jihvamuliya through upadhmaniya U+0CF1-U+0CF2 (2), the Malayalam
# letter vedic anusvara U+0D04, the Malayalam letters a through vocalic
# l U+0D05-U+0D0C (8), the Malayalam letters e through ai U+0D0E-U+0D10
# (3) and the Malayalam letters o through nga U+0D12-U+0D19 (8), from
# the Kannada letter ga U+0C97 through the Malayalam letter nga U+0D19;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge
# distinct classes; 128,543 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Malayalam letters ca through ha U+0D1A-U+0D39 (32), the Malayalam
# letter ttta U+0D3A, the Malayalam sign avagraha U+0D3D, the Malayalam
# letter dot reph U+0D4E, the Malayalam letters chillu m through chillu
# lll U+0D54-U+0D56 (3), the Malayalam letter archaic ii U+0D5F, the
# Malayalam letters vocalic rr through vocalic ll U+0D60-U+0D61 (2), the
# Malayalam letters chillu nn through chillu k U+0D7A-U+0D7F (6) and the
# Sinhala letters ayanna through eyanna U+0D85-U+0D91 (13), from the
# Malayalam letter ca U+0D1A through the Sinhala letter eyanna U+0D91;
# the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge
# distinct classes; 128,483 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Sinhala letters eeyanna through auyanna U+0D92-U+0D96 (5), the Sinhala
# letters alpapraana kayanna through dantaja nayanna U+0D9A-U+0DB1 (24),
# the Sinhala letters sanyaka dayanna through rayanna U+0DB3-U+0DBB (9),
# the Sinhala letter dantaja layanna U+0DBD, the Sinhala letters vayanna
# through fayanna U+0DC0-U+0DC6 (7) and the Thai characters ko kai through
# do chada U+0E01-U+0E0E (14), from the Sinhala letter eeyanna U+0D92
# through the Thai character do chada U+0E0E; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 128,423 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Thai characters to patak through sara a U+0E0F-U+0E30 (34), the Thai
# character sara aa U+0E32, the Thai characters sara e through lakkhangyao
# U+0E40-U+0E45 (6), the Lao letters ko through kho sung U+0E81-U+0E82
# (2), the Lao letter kho tam U+0E84, the Lao letters pali gha through so
# tam U+0E86-U+0E8A (5) and the Lao letters pali jha through tho sung
# U+0E8C-U+0E96 (11), from the Thai character to patak U+0E0F through the
# Lao letter tho sung U+0E96; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 128,363 of the 129,453 other letters
# that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Lao
# letters tho tam through lo ling U+0E97-U+0EA3 (13), the Lao letter lo loot
# U+0EA5, the Lao letters wo through vowel sign a U+0EA7-U+0EB0 (10), the Lao
# vowel sign aa U+0EB2, the Lao semivowel sign nyo U+0EBD, the Lao vowel signs
# e through ai U+0EC0-U+0EC4 (5), the Lao letters khmu go through khmu nyo
# U+0EDE-U+0EDF (2), the Tibetan syllable om U+0F00, the Tibetan letters ka
# through ga U+0F40-U+0F42 (3), the Tibetan letters nga through ja
# U+0F44-U+0F47 (4), the Tibetan letters nya through dda U+0F49-U+0F4C (4),
# the Tibetan letters nna through da U+0F4E-U+0F51 (4), the Tibetan letters na
# through ba U+0F53-U+0F56 (4), the Tibetan letters ma through dza
# U+0F58-U+0F5B (4) and the Tibetan letters wa through za U+0F5D-U+0F5F (3),
# from the Lao letter tho tam U+0E97 through the Tibetan letter za U+0F5F; the
# 60 forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 128,303
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Tibetan
# letters -a through a U+0F60-U+0F68 (9), the Tibetan letters fixed-form ra
# through rra U+0F6A-U+0F6C (3), the Tibetan signs lce tsa can through
# inverted mchu can U+0F88-U+0F8C (5) and the Myanmar letters ka through au
# U+1000-U+102A (43), from the Tibetan letter -a U+0F60 through the Myanmar
# letter au U+102A; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and merge
# distinct classes; 128,243 of the 129,453 other letters that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Myanmar letter great sa U+103F, the Myanmar letters sha through
# vocalic ll U+1050-U+1055 (6), the Myanmar letters mon nga through bbe
# U+105A-U+105D (4), the Myanmar letter sgaw karen sha U+1061, the
# Myanmar letters western pwo karen tha through pwa U+1065-U+1066 (2),
# the Myanmar letters eastern pwo karen nna through ghwa U+106E-U+1070
# (3), the Myanmar letters shan ka through ha U+1075-U+1081 (13), the
# Myanmar letter rumai palaung fa U+108E, and the Hangul letters
# choseong kiyeok through mieum-pieup U+1100-U+111C (29), from the
# Myanmar letter great sa U+103F through the Hangul choseong mieum-pieup
# U+111C; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and
# merge distinct classes; 128,183 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Hangul choseong kapyeounmieum through ssanghieuh U+111D-U+1158
# (60), from the Hangul choseong kapyeounmieum U+111D through the Hangul
# choseong ssanghieuh U+1158; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 128,123 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Hangul choseong yeorinhieuh through filler U+1159-U+115F (7) and the
# Hangul jungseong filler through yu-i U+1160-U+1194 (53), from the
# Hangul choseong yeorinhieuh U+1159 through the Hangul jungseong yu-i
# U+1194; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and
# merge distinct classes; 128,063 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Hangul jungseong eu-u through yo-yae U+1195-U+11A7 (19) and the Hangul
# jongseong kiyeok through ssangrieul U+11A8-U+11D0 (41), from the
# Hangul jungseong eu-u U+1195 through the Hangul jongseong ssangrieul
# U+11D0; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and
# merge distinct classes; 128,003 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Hangul jongseong rieul-mieum-kiyeok through ssangnieun U+11D1-U+11FF (47)
# and the Ethiopic syllable ha through lee U+1200-U+120C (13), from the
# Hangul jongseong rieul-mieum-kiyeok U+11D1 through the Ethiopic syllable
# lee U+120C; the 60 forms none expand through NFKC and none are matched
# below, so folding one would erase the letter its label carries and merge
# distinct classes; 127,943 of the 129,453 other letters that stay unchanged
# under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Ethiopic syllable le through qwa U+120D-U+1248 (60), from the Ethiopic
# syllable le U+120D through the Ethiopic syllable qwa U+1248; the 60 forms
# none expand through NFKC and none are matched below, so folding one would
# erase the letter its label carries and merge distinct classes; 127,883 of
# the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Ethiopic syllable qwi through qwe U+124A-U+124D (4), the Ethiopic syllable
# qha through qho U+1250-U+1256 (7), the Ethiopic syllable qhwa U+1258 (1),
# the Ethiopic syllable qhwi through qhwe U+125A-U+125D (4), the Ethiopic
# syllable ba through xwa U+1260-U+1288 (41) and the Ethiopic syllable xwi
# through xwee U+128A-U+128C (3), from the Ethiopic syllable qwi U+124A
# through the Ethiopic syllable xwee U+128C; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 127,823 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Ethiopic syllable xwe U+128D (1), the Ethiopic syllable na through kwa
# U+1290-U+12B0 (33), the Ethiopic syllable kwi through kwe U+12B2-U+12B5 (4),
# the Ethiopic syllable kxa through kxo U+12B8-U+12BE (7), the Ethiopic
# syllable kxwa U+12C0 (1), the Ethiopic syllable kxwi through kxwe
# U+12C2-U+12C5 (4) and the Ethiopic syllable wa through pharyngeal u
# U+12C8-U+12D1 (10), from the Ethiopic syllable xwe U+128D through the
# Ethiopic syllable pharyngeal u U+12D1; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 127,763 of the 129,453 other letters
# that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Ethiopic syllable pharyngeal i through pharyngeal o U+12D2-U+12D6 (5) and
# the Ethiopic syllable za through go U+12D8-U+130E (55), from the Ethiopic
# syllable pharyngeal i U+12D2 through the Ethiopic syllable go U+130E; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 127,703
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Ethiopic syllable goa through gwa U+130F-U+1310 (2), the Ethiopic syllable
# gwi through gwe U+1312-U+1315 (4) and the Ethiopic syllable gga through fe
# U+1318-U+134D (54), from the Ethiopic syllable goa U+130F through the
# Ethiopic syllable fe U+134D; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the letter its label carries
# and merge distinct classes; 127,643 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Ethiopic
# syllable fo through fya U+134E-U+135A (13), the Ethiopic syllable sebatbeit
# mwa through pwe U+1380-U+138F (16) and the Canadian syllabics e through final
# acute U+1401-U+141F (31), from the Ethiopic syllable fo U+134E through the
# Canadian syllabics final acute U+141F; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 127,583 of the 129,453 other letters that
# stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics final grave through twii U+1420-U+145B (60), from the Canadian
# syllabics final grave U+1420 through the Canadian syllabics twii U+145B; the
# 60 forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 127,523
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics west-cree twii through west-cree cwii U+145C-U+1497 (60), from the
# Canadian syllabics west-cree twii U+145C through the Canadian syllabics
# west-cree cwii U+1497; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 127,463 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics cwo through le U+1498-U+14D3 (60), from the Canadian syllabics cwo
# U+1498 through the Canadian syllabics le U+14D3; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 127,403 of the 129,453
# other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics laai through naskapi scwa U+14D4-U+150F (60), from the Canadian
# syllabics laai U+14D4 through the Canadian syllabics naskapi scwa U+150F; the
# 60 forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 127,343 of
# the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics she through ra U+1510-U+154B (60), from the Canadian syllabics she
# U+1510 through the Canadian syllabics ra U+154B; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the letter
# its label carries and merge distinct classes; 127,283 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics raa through tlhi U+154C-U+1587 (60), from the Canadian syllabics raa
# U+154C through the Canadian syllabics tlhi U+1587; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the letter
# its label carries and merge distinct classes; 127,223 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics tlho through sayisi ha U+1588-U+15C3 (60), from the Canadian
# syllabics tlho U+1588 through the Canadian syllabics sayisi ha U+15C3; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 127,163
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics carrier ghu through carrier kki U+15C4-U+15FF (60), from the
# Canadian syllabics carrier ghu U+15C4 through the Canadian syllabics carrier
# kki U+15FF; the 60 forms none expand through NFKC and none are matched below,
# so folding one would erase the letter its label carries and merge distinct
# classes; 127,103 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics carrier kka through carrier tlo U+1600-U+163B (60), from the
# Canadian syllabics carrier kka U+1600 through the Canadian syllabics carrier
# tlo U+163B; the 60 forms none expand through NFKC and none are matched below,
# so folding one would erase the letter its label carries and merge distinct
# classes; 127,043 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics carrier tle through carrier ttsa U+163C-U+166C (49) and the
# Canadian syllabics qai through woods-cree thwii U+166F-U+1679 (11), from the
# Canadian syllabics carrier tle U+163C through the Canadian syllabics
# woods-cree thwii U+1679; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 126,983 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Canadian
# syllabics woods-cree thwo through blackfoot w U+167A-U+167F (6), the Ogham
# letter beith through peith U+1681-U+169A (26) and the Runic letter fehu feoh
# fe f through haegl h U+16A0-U+16BB (28), from the Canadian syllabics
# woods-cree thwo U+167A through the Runic letter haegl h U+16BB; the 60 forms
# none expand through NFKC and none are matched below, so folding one would
# erase the letter its label carries and merge distinct classes; 126,923 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Runic
# letter long-branch-hagall h through x U+16BC-U+16EA (47), the Runic letter
# k through franks casket aesc U+16F1-U+16F8 (8) and the Tagalog letter a
# through ga U+1700-U+1704 (5), from the Runic letter long-branch-hagall h
# U+16BC through the Tagalog letter ga U+1704; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 126,863 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Tagalog letter nga through ha U+1705-U+1711 (13), the Tagalog letter
# archaic ra through Hanunoo letter ha U+171F-U+1731 (19), the Buhid letter
# a through ha U+1740-U+1751 (18) and the Tagbanwa letter a through pa
# U+1760-U+1769 (10), from the Tagalog letter nga U+1705 through the
# Tagbanwa letter pa U+1769; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the letter its label carries
# and merge distinct classes; 126,803 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Tagbanwa letter ba through ya U+176A-U+176C (3), the Tagbanwa letter la
# through sa U+176E-U+1770 (3), the Khmer letter ka through independent
# vowel qau U+1780-U+17B3 (52), the Khmer sign avakrahasanya U+17DC (1) and
# the Mongolian letter a U+1820 (1), from the Tagbanwa letter ba U+176A
# through the Mongolian letter a U+1820; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 126,743 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Mongolian letter e through chi U+1821-U+1842 (34) and the Mongolian letter
# todo e through sibe e U+1844-U+185D (26), from the Mongolian letter e
# U+1821 through the Mongolian letter sibe e U+185D; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the letter its label carries and merge distinct classes; 126,683 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# mongolian letter sibe i through cha with two dots U+185E-U+1878 (27), the
# mongolian letter ali gali anusvara one through inverted ubadama
# U+1880-U+1884 (5) and the Mongolian letter ali gali a through manchu ali
# gali ssa U+1887-U+18A2 (28), from the Mongolian letter sibe i U+185E
# through the Mongolian letter manchu ali gali ssa U+18A2; the 60 forms none
# expand through NFKC and none are matched below, so folding one would erase
# the letter its label carries and merge distinct classes; 126,623 of the
# 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# mongolian letter manchu ali gali cya through bha U+18A3-U+18A8 (6), the
# mongolian letter manchu ali gali lha U+18AA (1) and the Canadian syllabics
# oy through thwa U+18B0-U+18E4 (53), from the Mongolian letter manchu ali
# gali cya U+18A3 through the Canadian syllabics thwa U+18E4; the 60 forms
# none expand through NFKC and none are matched below, so folding one would
# erase the letter its label carries and merge distinct classes; 126,563 of
# the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Canadian syllabics tthwe through carrier dental s U+18E5-U+18F5 (17), the
# Limbu vowel-carrier letter through letter tra U+1900-U+191E (31) and the Tai
# le letter ka through ma U+1950-U+195B (12), from the Canadian syllabics
# tthwe U+18E5 through the Tai le letter ma U+195B; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 126,503 of the 129,453
# other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Tai le
# letter fa through ai U+195C-U+196D (18), the Tai le letter tone-2 through
# tone-6 U+1970-U+1974 (5) and the New tai lue letter high qa through low da
# U+1980-U+19A4 (37), from the Tai le letter fa U+195C through the New tai lue
# letter low da U+19A4; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 126,443 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the New tai
# lue letter low ba through low sua U+19A5-U+19AB (7), the New tai lue vowel
# sign vowel shortener through tone mark-2 U+19B0-U+19C9 (26), the Buginese
# letter ka through ha U+1A00-U+1A16 (23) and the Tai tham letter high ka
# through low ka U+1A20-U+1A23 (4), from the New tai lue letter low ba U+19A5
# through the Tai tham letter low ka U+1A23; the 60 forms none expand through
# NFKC and none are matched below, so folding one would erase the letter its
# label carries and merge distinct classes; 126,383 of the 129,453 other
# letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Tai tham
# letter low kxa through great sa U+1A24-U+1A54 (49) and the Balinese letter
# akara through ekara U+1B05-U+1B0F (11), from the Tai tham letter low kxa
# U+1A24 through the Balinese letter ekara U+1B0F; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 126,323 of the 129,453
# other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Balinese
# letter aikara through ha U+1B10-U+1B33 (36), the Balinese letter kaf sasak
# through archaic jnya U+1B45-U+1B4C (8) and the Sundanese letter a through ta
# U+1B83-U+1B92 (16), from the Balinese letter aikara U+1B10 through the
# Sundanese letter ta U+1B92; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the letter its label carries
# and merge distinct classes; 126,263 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Sundanese letter da through ha U+1B93-U+1BA0 (14), the Sundanese letter kha
# through sya U+1BAE-U+1BAF (2), the Sundanese avagraha through letter final m
# U+1BBA-U+1BBF (6) and the Batak letter a through u U+1BC0-U+1BE5 (38), from
# the Sundanese letter da U+1B93 through the Batak letter u U+1BE5; the 60
# forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 126,203
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Lepcha
# letter ka through a U+1C00-U+1C23 (36), the Lepcha letter tta through dda
# U+1C4D-U+1C4F (3) and the Ol chiki letter la through le U+1C5A-U+1C6E (21),
# from the Lepcha letter ka U+1C00 through the Ol chiki letter le U+1C6E; the
# 60 forms none expand through NFKC and none are matched below, so folding one
# would erase the letter its label carries and merge distinct classes; 126,143
# of the 129,453 other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Ol chiki
# letter ep through oh U+1C6F-U+1C77 (9), the Vedic sign anusvara antargomukha
# through anusvara vamgomukha with tail U+1CE9-U+1CEC (4), the Vedic sign
# hexiform long anusvara through rotated ardhavisarga U+1CEE-U+1CF3 (6), the
# Vedic sign jihvamuliya through upadhmaniya U+1CF5-U+1CF6 (2), the Vedic sign
# double anusvara antargomukha U+1CFA (1) and the Tifinagh letter ya through
# yarr U+2D30-U+2D55 (38), from the Ol chiki letter ep U+1C6F through the
# Tifinagh letter yarr U+2D55; the 60 forms none expand through NFKC and none
# are matched below, so folding one would erase the letter its label carries
# and merge distinct classes; 126,083 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Tifinagh
# letter yagh through yo U+2D56-U+2D67 (18), the Ethiopic syllable loa through
# ggwe U+2D80-U+2D96 (23), the Ethiopic syllable ssa through sso U+2DA0-U+2DA6
# (7), the Ethiopic syllable cca through cco U+2DA8-U+2DAE (7) and the Ethiopic
# syllable zza through zzee U+2DB0-U+2DB4 (5), from the tifinagh letter yagh
# U+2D56 through the ethiopic syllable zzee U+2DB4; the 60 forms none expand
# through NFKC and none are matched below, so folding one would erase the
# letter its label carries and merge distinct classes; 126,023 of the 129,453
# other letters that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Ethiopic
# syllable zze through zzo U+2DB5-U+2DB6 (2), the Ethiopic syllable ccha
# through ccho U+2DB8-U+2DBE (7), the Ethiopic syllable qya through qyo
# U+2DC0-U+2DC6 (7), the Ethiopic syllable kya through kyo U+2DC8-U+2DCE (7),
# the Ethiopic syllable xya through xyo U+2DD0-U+2DD6 (7), the Ethiopic
# syllable gya through gyo U+2DD8-U+2DDE (7), the Ideographic closing mark
# U+3006 (1), the Masu mark U+303C (1) and the Hiragana letter small a through
# sa U+3041-U+3055 (21), from the ethiopic syllable zze U+2DB5 through the
# hiragana letter sa U+3055; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 125,963 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Hiragana
# letter za through we U+3056-U+3091 (60), from the hiragana letter za U+3056
# through the hiragana letter we U+3091; the 60 forms none expand through NFKC
# and none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 125,903 of the 129,453 other letters that
# stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the Hiragana
# letter wo through small ke U+3092-U+3096 (5) and the Katakana letter small a
# through pu U+30A1-U+30D7 (55), from the hiragana letter wo U+3092 through the
# katakana letter pu U+30D7; the 60 forms none expand through NFKC and none are
# matched below, so folding one would erase the letter its label carries and
# merge distinct classes; 125,843 of the 129,453 other letters that stay
# unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Katakana letter he through vo U+30D8-U+30FA (35) and the Bopomofo letter b
# through eh U+3105-U+311D (25), from the katakana letter he U+30D8 through
# the bopomofo letter eh U+311D; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 125,783 of the 129,453 other letters
# that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Bopomofo letter ai through nn U+311E-U+312F (18), the Bopomofo letter bu
# through ah U+31A0-U+31BF (32) and the Katakana letter small ku through small
# ho U+31F0-U+31F9 (10), from the bopomofo letter ai U+311E through the
# katakana letter small ho U+31F9; the 60 forms none expand through NFKC and
# none are matched below, so folding one would erase the letter its label
# carries and merge distinct classes; 125,723 of the 129,453 other letters
# that stay unchanged under NFKC remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the
# Katakana letter small mu through small ro U+31FA-U+31FF (6) and the CJK
# unified ideograph-3400 through ideograph-3435 U+3400-U+3435 (54), from the
# katakana letter small mu U+31FA through the cjk unified ideograph-3435
# U+3435; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,663 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3436 through ideograph-3471 U+3436-U+3471 (60), from the
# cjk unified ideograph-3436 U+3436 through the cjk unified ideograph-3471
# U+3471; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,603 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3472 through ideograph-34AD U+3472-U+34AD (60), from the
# cjk unified ideograph-3472 U+3472 through the cjk unified ideograph-34ad
# U+34AD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,543 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-34AE through ideograph-34E9 U+34AE-U+34E9 (60), from the
# cjk unified ideograph-34ae U+34AE through the cjk unified ideograph-34e9
# U+34E9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,483 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-34EA through ideograph-3525 U+34EA-U+3525 (60), from the
# cjk unified ideograph-34ea U+34EA through the cjk unified ideograph-3525
# U+3525; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,423 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3526 through ideograph-3561 U+3526-U+3561 (60), from the
# cjk unified ideograph-3526 U+3526 through the cjk unified ideograph-3561
# U+3561; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,363 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3562 through ideograph-359D U+3562-U+359D (60), from the
# cjk unified ideograph-3562 U+3562 through the cjk unified ideograph-359d
# U+359D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,303 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-359E through ideograph-35D9 U+359E-U+35D9 (60), from the
# cjk unified ideograph-359e U+359E through the cjk unified ideograph-35d9
# U+35D9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,243 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-35da through ideograph-3615 U+35DA-U+3615 (60), from the
# cjk unified ideograph-35da U+35DA through the cjk unified ideograph-3615
# U+3615; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,183 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3616 through ideograph-3651 U+3616-U+3651 (60), from the
# cjk unified ideograph-3616 U+3616 through the cjk unified ideograph-3651
# U+3651; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,123 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3652 through ideograph-368d U+3652-U+368D (60), from the
# cjk unified ideograph-3652 U+3652 through the cjk unified ideograph-368d
# U+368D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,063 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-368e through ideograph-36c9 U+368E-U+36C9 (60), from the
# cjk unified ideograph-368e U+368E through the cjk unified ideograph-36c9
# U+36C9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 125,003 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-36ca through ideograph-3705 U+36CA-U+3705 (60), from the
# cjk unified ideograph-36ca U+36CA through the cjk unified ideograph-3705
# U+3705; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,943 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3706 through ideograph-3741 U+3706-U+3741 (60), from the
# cjk unified ideograph-3706 U+3706 through the cjk unified ideograph-3741
# U+3741; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,883 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3742 through ideograph-377d U+3742-U+377D (60), from the
# cjk unified ideograph-3742 U+3742 through the cjk unified ideograph-377d
# U+377D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,823 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-377e through ideograph-37b9 U+377E-U+37B9 (60), from the
# cjk unified ideograph-377e U+377E through the cjk unified ideograph-37b9
# U+37B9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,763 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-37ba through ideograph-37f5 U+37BA-U+37F5 (60), from the
# cjk unified ideograph-37ba U+37BA through the cjk unified ideograph-37f5
# U+37F5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,703 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-37f6 through ideograph-3831 U+37F6-U+3831 (60), from the
# cjk unified ideograph-37f6 U+37F6 through the cjk unified ideograph-3831
# U+3831; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,643 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3832 through ideograph-386d U+3832-U+386D (60), from the
# cjk unified ideograph-3832 U+3832 through the cjk unified ideograph-386d
# U+386D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,583 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-386e through ideograph-38a9 U+386E-U+38A9 (60), from the
# cjk unified ideograph-386e U+386E through the cjk unified ideograph-38a9
# U+38A9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,523 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-38aa through ideograph-38e5 U+38AA-U+38E5 (60), from the
# cjk unified ideograph-38aa U+38AA through the cjk unified ideograph-38e5
# U+38E5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,463 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-38e6 through ideograph-3921 U+38E6-U+3921 (60), from the
# cjk unified ideograph-38e6 U+38E6 through the cjk unified ideograph-3921
# U+3921; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,403 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3922 through ideograph-395d U+3922-U+395D (60), from the
# cjk unified ideograph-3922 U+3922 through the cjk unified ideograph-395d
# U+395D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,343 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-395e through ideograph-3999 U+395E-U+3999 (60), from the
# cjk unified ideograph-395e U+395E through the cjk unified ideograph-3999
# U+3999; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,283 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-399a through ideograph-39d5 U+399A-U+39D5 (60), from the
# cjk unified ideograph-399a U+399A through the cjk unified ideograph-39d5
# U+39D5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,223 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-39d6 through ideograph-3a11 U+39D6-U+3A11 (60), from the
# cjk unified ideograph-39d6 U+39D6 through the cjk unified ideograph-3a11
# U+3A11; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,163 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3a12 through ideograph-3a4d U+3A12-U+3A4D (60), from the
# cjk unified ideograph-3a12 U+3A12 through the cjk unified ideograph-3a4d
# U+3A4D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,103 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3a4e through ideograph-3a89 U+3A4E-U+3A89 (60), from the
# cjk unified ideograph-3a4e U+3A4E through the cjk unified ideograph-3a89
# U+3A89; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 124,043 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3a8a through ideograph-3ac5 U+3A8A-U+3AC5 (60), from the
# cjk unified ideograph-3a8a U+3A8A through the cjk unified ideograph-3ac5
# U+3AC5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,983 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3ac6 through ideograph-3b01 U+3AC6-U+3B01 (60), from the
# cjk unified ideograph-3ac6 U+3AC6 through the cjk unified ideograph-3b01
# U+3B01; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,923 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3b02 through ideograph-3b3d U+3B02-U+3B3D (60), from the
# cjk unified ideograph-3b02 U+3B02 through the cjk unified ideograph-3b3d
# U+3B3D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,863 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3b3e through ideograph-3b79 U+3B3E-U+3B79 (60), from the
# cjk unified ideograph-3b3e U+3B3E through the cjk unified ideograph-3b79
# U+3B79; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,803 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3b7a through ideograph-3bb5 U+3B7A-U+3BB5 (60), from the
# cjk unified ideograph-3b7a U+3B7A through the cjk unified ideograph-3bb5
# U+3BB5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,743 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3bb6 through ideograph-3bf1 U+3BB6-U+3BF1 (60), from the
# cjk unified ideograph-3bb6 U+3BB6 through the cjk unified ideograph-3bf1
# U+3BF1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,683 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3bf2 through ideograph-3c2d U+3BF2-U+3C2D (60), from the
# cjk unified ideograph-3bf2 U+3BF2 through the cjk unified ideograph-3c2d
# U+3C2D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,623 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3c2e through ideograph-3c69 U+3C2E-U+3C69 (60), from the
# cjk unified ideograph-3c2e U+3C2E through the cjk unified ideograph-3c69
# U+3C69; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,563 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3c6a through ideograph-3ca5 U+3C6A-U+3CA5 (60), from the
# cjk unified ideograph-3c6a U+3C6A through the cjk unified ideograph-3ca5
# U+3CA5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,503 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3ca6 through ideograph-3ce1 U+3CA6-U+3CE1 (60), from the
# cjk unified ideograph-3ca6 U+3CA6 through the cjk unified ideograph-3ce1
# U+3CE1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,443 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3ce2 through ideograph-3d1d U+3CE2-U+3D1D (60), from the
# cjk unified ideograph-3ce2 U+3CE2 through the cjk unified ideograph-3d1d
# U+3D1D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,383 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3d1e through ideograph-3d59 U+3D1E-U+3D59 (60), from the
# cjk unified ideograph-3d1e U+3D1E through the cjk unified ideograph-3d59
# U+3D59; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,323 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3d5a through ideograph-3d95 U+3D5A-U+3D95 (60), from the
# cjk unified ideograph-3d5a U+3D5A through the cjk unified ideograph-3d95
# U+3D95; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,263 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3d96 through ideograph-3dd1 U+3D96-U+3DD1 (60), from the
# cjk unified ideograph-3d96 U+3D96 through the cjk unified ideograph-3dd1
# U+3DD1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,203 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3dd2 through ideograph-3e0d U+3DD2-U+3E0D (60), from the
# cjk unified ideograph-3dd2 U+3DD2 through the cjk unified ideograph-3e0d
# U+3E0D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,143 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3e0e through ideograph-3e49 U+3E0E-U+3E49 (60), from the
# cjk unified ideograph-3e0e U+3E0E through the cjk unified ideograph-3e49
# U+3E49; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,083 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3e4a through ideograph-3e85 U+3E4A-U+3E85 (60), from the
# cjk unified ideograph-3e4a U+3E4A through the cjk unified ideograph-3e85
# U+3E85; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 123,023 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3e86 through ideograph-3ec1 U+3E86-U+3EC1 (60), from the
# cjk unified ideograph-3e86 U+3E86 through the cjk unified ideograph-3ec1
# U+3EC1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,963 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3ec2 through ideograph-3efd U+3EC2-U+3EFD (60), from the
# cjk unified ideograph-3ec2 U+3EC2 through the cjk unified ideograph-3efd
# U+3EFD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,903 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3efe through ideograph-3f39 U+3EFE-U+3F39 (60), from the
# cjk unified ideograph-3efe U+3EFE through the cjk unified ideograph-3f39
# U+3F39; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,843 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3f3a through ideograph-3f75 U+3F3A-U+3F75 (60), from the
# cjk unified ideograph-3f3a U+3F3A through the cjk unified ideograph-3f75
# U+3F75; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,783 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3f76 through ideograph-3fb1 U+3F76-U+3FB1 (60), from the
# cjk unified ideograph-3f76 U+3F76 through the cjk unified ideograph-3fb1
# U+3FB1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,723 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3fb2 through ideograph-3fed U+3FB2-U+3FED (60), from the
# cjk unified ideograph-3fb2 U+3FB2 through the cjk unified ideograph-3fed
# U+3FED; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,663 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-3fee through ideograph-4029 U+3FEE-U+4029 (60), from the
# cjk unified ideograph-3fee U+3FEE through the cjk unified ideograph-4029
# U+4029; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,603 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-402a through ideograph-4065 U+402A-U+4065 (60), from the
# cjk unified ideograph-402a U+402A through the cjk unified ideograph-4065
# U+4065; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,543 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4066 through ideograph-40a1 U+4066-U+40A1 (60), from the
# cjk unified ideograph-4066 U+4066 through the cjk unified ideograph-40a1
# U+40A1; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,483 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-40a2 through ideograph-40dd U+40A2-U+40DD (60), from the
# cjk unified ideograph-40a2 U+40A2 through the cjk unified ideograph-40dd
# U+40DD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,423 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-40de through ideograph-4119 U+40DE-U+4119 (60), from the
# cjk unified ideograph-40de U+40DE through the cjk unified ideograph-4119
# U+4119; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,363 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-411a through ideograph-4155 U+411A-U+4155 (60), from the
# cjk unified ideograph-411a U+411A through the cjk unified ideograph-4155
# U+4155; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,303 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4156 through ideograph-4191 U+4156-U+4191 (60), from the
# cjk unified ideograph-4156 U+4156 through the cjk unified ideograph-4191
# U+4191; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,243 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4192 through ideograph-41cd U+4192-U+41CD (60), from the
# cjk unified ideograph-4192 U+4192 through the cjk unified ideograph-41cd
# U+41CD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,183 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-41ce through ideograph-4209 U+41CE-U+4209 (60), from the
# cjk unified ideograph-41ce U+41CE through the cjk unified ideograph-4209
# U+4209; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,123 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-420a through ideograph-4245 U+420A-U+4245 (60), from the
# cjk unified ideograph-420a U+420A through the cjk unified ideograph-4245
# U+4245; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,063 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4246 through ideograph-4281 U+4246-U+4281 (60), from the
# cjk unified ideograph-4246 U+4246 through the cjk unified ideograph-4281
# U+4281; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 122,003 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4282 through ideograph-42bd U+4282-U+42BD (60), from the
# cjk unified ideograph-4282 U+4282 through the cjk unified ideograph-42bd
# U+42BD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,943 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-42be through ideograph-42f9 U+42BE-U+42F9 (60), from the
# cjk unified ideograph-42be U+42BE through the cjk unified ideograph-42f9
# U+42F9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,883 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-42fa through ideograph-4335 U+42FA-U+4335 (60), from the
# cjk unified ideograph-42fa U+42FA through the cjk unified ideograph-4335
# U+4335; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,823 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4336 through ideograph-4371 U+4336-U+4371 (60), from the
# cjk unified ideograph-4336 U+4336 through the cjk unified ideograph-4371
# U+4371; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,763 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4372 through ideograph-43ad U+4372-U+43AD (60), from the
# cjk unified ideograph-4372 U+4372 through the cjk unified ideograph-43ad
# U+43AD; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,703 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-43ae through ideograph-43e9 U+43AE-U+43E9 (60), from the
# cjk unified ideograph-43ae U+43AE through the cjk unified ideograph-43e9
# U+43E9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,643 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-43ea through ideograph-4425 U+43EA-U+4425 (60), from the
# cjk unified ideograph-43ea U+43EA through the cjk unified ideograph-4425
# U+4425; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,583 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4426 through ideograph-4461 U+4426-U+4461 (60), from the
# cjk unified ideograph-4426 U+4426 through the cjk unified ideograph-4461
# U+4461; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,523 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4462 through ideograph-449d U+4462-U+449D (60), from the
# cjk unified ideograph-4462 U+4462 through the cjk unified ideograph-449d
# U+449D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,463 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-449e through ideograph-44d9 U+449E-U+44D9 (60), from the
# cjk unified ideograph-449e U+449E through the cjk unified ideograph-44d9
# U+44D9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,403 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-44da through ideograph-4515 U+44DA-U+4515 (60), from the
# cjk unified ideograph-44da U+44DA through the cjk unified ideograph-4515
# U+4515; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,343 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4516 through ideograph-4551 U+4516-U+4551 (60), from the
# cjk unified ideograph-4516 U+4516 through the cjk unified ideograph-4551
# U+4551; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,283 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4552 through ideograph-458d U+4552-U+458D (60), from the
# cjk unified ideograph-4552 U+4552 through the cjk unified ideograph-458d
# U+458D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,223 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-458e through ideograph-45c9 U+458E-U+45C9 (60), from the
# cjk unified ideograph-458e U+458E through the cjk unified ideograph-45c9
# U+45C9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,163 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-45ca through ideograph-4605 U+45CA-U+4605 (60), from the
# cjk unified ideograph-45ca U+45CA through the cjk unified ideograph-4605
# U+4605; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,103 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4606 through ideograph-4641 U+4606-U+4641 (60), from the
# cjk unified ideograph-4606 U+4606 through the cjk unified ideograph-4641
# U+4641; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 121,043 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4642 through ideograph-467d U+4642-U+467D (60), from the
# cjk unified ideograph-4642 U+4642 through the cjk unified ideograph-467d
# U+467D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,983 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-467e through ideograph-46b9 U+467E-U+46B9 (60), from the
# cjk unified ideograph-467e U+467E through the cjk unified ideograph-46b9
# U+46B9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,923 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-46ba through ideograph-46f5 U+46BA-U+46F5 (60), from the
# cjk unified ideograph-46ba U+46BA through the cjk unified ideograph-46f5
# U+46F5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,863 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-46f6 through ideograph-4731 U+46F6-U+4731 (60), from the
# cjk unified ideograph-46f6 U+46F6 through the cjk unified ideograph-4731
# U+4731; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,803 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4732 through ideograph-476d U+4732-U+476D (60), from the
# cjk unified ideograph-4732 U+4732 through the cjk unified ideograph-476d
# U+476D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,743 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-476e through ideograph-47a9 U+476E-U+47A9 (60), from the
# cjk unified ideograph-476e U+476E through the cjk unified ideograph-47a9
# U+47A9; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,683 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-47aa through ideograph-47e5 U+47AA-U+47E5 (60), from the
# cjk unified ideograph-47aa U+47AA through the cjk unified ideograph-47e5
# U+47E5; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,623 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-47e6 through ideograph-4821 U+47E6-U+4821 (60), from the
# cjk unified ideograph-47e6 U+47E6 through the cjk unified ideograph-4821
# U+4821; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,563 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-4822 through ideograph-485d U+4822-U+485D (60), from the
# cjk unified ideograph-4822 U+4822 through the cjk unified ideograph-485d
# U+485D; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,503 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
# The next other letters that stay unchanged under NFKC also stay: the CJK
# unified ideograph-485e through ideograph-4899 U+485E-U+4899 (60), from the
# cjk unified ideograph-485e U+485E through the cjk unified ideograph-4899
# U+4899; the 60 forms none expand through NFKC and none are matched below, so
# folding one would erase the letter its label carries and merge distinct
# classes; 120,443 of the 129,453 other letters that stay unchanged under NFKC
# remain unpinned.
_LABEL_SEPARATORS = re.compile(
    r"[\s_.\-/:|\\;,+&@#~*=%$!?^'\"\`()\[\]{}<>\u2018\u2019"
    r"\u201a\u201b\u201c\u201d\u201e\u201f\u2039\u203a"
    r"\u00ab\u00bb\u2032"
    r"\u2010-\u2015\u2212\u2044\u2215\u00b7\u2022"
    r"\u30fb\u2027\u2023\u2043\u2216\u29f5-\u29f9"
    r"\u2571\u29f4\u2041\u27cb\u29fb"
    r"\u27cc\u29fa\u2042\u2217\u22c6\u00d7\u2572"
    r"\u00a6\u2016\u2758\u2040\u203f\u2054"
    r"\u00f7\u2715\u2716\u204e\u2219\u22c5"
    r"\u2020\u2021\u00a7\u00b6\u2030\u203b"
    r"\u00a2\u00a3\u00a4\u00a5\u20ac\u00a9\u00ae\u00b0\u2031"
    r"\u2260\u2264\u2265\u2248\u221e\u221a\u00b1\u2213\u223c"
    r"\u2190-\u2194\u21d2\u27f6\u2794\u25b6"
    r"\u2605\u2606\u2665\u2666\u2663\u2660\u25a0\u25cf"
    r"\u2713\u2714\u2717\u2718"
    r"\u2195-\u2199\u21d0\u21d1\u21d3-\u21d5\u27f5\u27f7"
    r"\u25a1\u25aa\u25ab\u25b2\u25b3\u25bc\u25bd"
    r"\u25c0\u25c1\u25c6\u25c7\u25cb"
    r"\u25a2-\u25a9\u25ad-\u25b1"
    r"\u25b4\u25b5\u25b8\u25b9\u25bb\u25be\u25bf"
    r"\u25c2-\u25c5\u25c8-\u25ca\u25cc-\u25ce"
    r"\u25ac\u25b7\u25ba\u25d0-\u25e1"
    r"\u25e2-\u25ff"
    r"\u2600-\u26ff"
    r"\u2700-\u27ff"
    r"\u2800-\u28ff"
    r"\u2900-\u29ff"
    r"\u2a00-\u2aff"
    r"\u2b00-\u2bff"
    r"\u222b\u0338"
    r"\u2200-\u22ff"
    r"\u2300-\u23ff"
    r"\u2400-\u2426\u2440-\u244a"
    r"\u2500-\u257f"
    r"\u2580-\u259f"
    r"\u2190-\u21ff"
    r"\u20a0-\u20bf"
    r"\u31c0-\u31e3\u2ff0-\u2ffb"
    r"\ua490-\ua4c6"
    r"\u2e80-\u2e99\u2e9b-\u2ef3"
    r"\U000101d0-\U000101fc"
    r"\ua700-\ua716"
    r"\U00010190-\U0001019c\U000101a0"
    r"\U00010100-\U00010102\U00010137-\U0001013f"
    r"\U00010179-\U00010189\U0001018c-\U0001018e"
    r"\u1360-\u1368"
    r"\U000115c1-\U000115d7"
    r"\u0830-\u083e"
    r"\u0700-\u070d"
    r"\u07f7-\u07f9"
    r"\u055a-\u055f\u0589\u058a"
    r"\u05f3\u05f4"
    r"\u0f04-\u0f12\u0f14"
    r"\u1800-\u180a"
    r"\u0f3a-\u0f3d\u0f85\u0fd0-\u0fd4\u0fd9\u0fda"
    r"\u17d4-\u17d6\u17d8-\u17da"
    r"\u104a-\u104f"
    r"\u1735\u1736"
    r"\u0e4f\u0e5a\u0e5b"
    r"\u1b5e-\u1b60"
    r"\u1b5a-\u1b5d\u1b7d\u1b7e"
    r"\u1a1e\u1a1f\u1944\u1945"
    r"\u1bfc-\u1bff\u1c3b-\u1c3f"
    r"\u1c7e\u1c7f\uaa5c-\uaa5f"
    r"\ua92e\ua92f\ua9c1-\ua9cd\ua9de\ua9df"
    r"\ua95f\uaade\uaadf"
    r"\ua874-\ua877\uaaf0\uaaf1\uabeb"
    r"\ua8ce\ua8cf\u1aa0-\u1aa6\u1aa8-\u1aad"
    r"\u1cc0-\u1cc7\u1cd3"
    r"\U00011660-\U0001166c\U00011f43-\U00011f4f"
    r"\U00011fff\U00012470-\U00012474\U00012ff1\U00012ff2\U00016a6e\U00016a6f"
    r"\U00011ef7\U00011ef8\U00016e97-\U00016e9a\U0001e95e\U0001e95f\U0001bc9f"
    r"\U00016af5\U00016b37-\U00016b3b\U00016b44\U0001039f\U000103d0\U0001056f\U00010857\U0001091f\U0001093f"
    r"\U00010a50-\U00010a58\U00010af0-\U00010af6"
    r"\U00010a7f\U00010b39-\U00010b3f"
    r"\U00010b99-\U00010b9c\U00010ead"
    r"\U00010f55-\U00010f59\U00010f86-\U00010f89"
    r"\U00011047-\U0001104d\U000110bb\U000110bc\U000110be-\U000110c1"
    r"\U00011140-\U00011143\U00011174\U00011175"
    r"\U000111c5-\U000111c8\U000111cd\U000111db"
    r"\U000111dd-\U000111df\U00011238-\U0001123d"
    r"\U000112a9\U0001144b-\U0001144f\U0001145a\U0001145b\U0001145d"
    r"\U000114c6\U00011641-\U00011643"
    r"\U000116b9\U0001173c-\U0001173e"
    r"\U0001183b\U00011944-\U00011946"
    r"\U000119e2\U00011a3f-\U00011a46"
    r"\U00011a9a-\U00011a9c\U00011a9e-\U00011aa2"
    r"\U00011b00-\U00011b09"
    r"\U00011c41-\U00011c45"
    r"\U00011c70\U00011c71"
    r"\U00016fe2\u00a1\u00bf\u05be\u05c0\u05c3\u05c6"
    r"\u0609\u060a\u060c\u060d\u061b\u061d\u061e\u061f"
    r"\u066a\u066b\u066c\u066d\u06d4\u085e\u0964\u0965\u0970"
    r"\u09fd\u0a76\u0af0\u0c77\u0c84\u0df4\u10fb"
    r"\u1400\u166e\u169b\u169c\u16eb-\u16ed\u2017\u2035\u0333"
    r"\u2038\u203d\u2045\u2046\u204a-\u204d"
    r"\u204f-\u2051\u2053\u2055\u2056\u2058-\u205e"
    r"\u2cf9-\u2cfc\u2cfe\u2cff\u2d70\u30a0"
    r"\ua4fe\ua4ff\ua60d-\ua60f"
    r"\ua673\ua67e\ua6f2-\ua6f5"
    r"\ua6f6\ua6f7\ua8f8-\ua8fa\ua8fc"
    r"\ufd3e\ufd3f\u058f\u060b\u07fe\u07ff"
    r"\u09f2\u09f3\u09fb\u0af1\u0bf9\u0e3f"
    r"\u17db\u20c0\ua838"
    r"\U00011fdd-\U00011fe0\U0001e2ff\U0001ecb0"
    r"\u0482\u058d\u058e\u060e\u060f\u06de\u06e9\u06fd\u06fe"
    r"\u07f6\u09fa\u0b70\u0bf3-\u0bf8\u0bfa"
    r"\u0c7f\u0d4f\u0d79\u0f01-\u0f03\u0f13\u0f15-\u0f17\u0f1a-\u0f1f\u0f34\u0f36\u0f38\u0fbe\u0fbf\u0fc0-\u0fc5\u0fc7-\u0fcc\u0fce\u0fcf\u0fd5-\u0fd8\u109e\u109f\u1390-\u1399\u166d\u1940\u19de\u19df\u19e0-\u19ff\u1b61-\u1b6a\u1b74-\u1b7c\u2104\u2108\u2114\u2117\u211e\u211f\u2123\u2125\u2127\u2129\u212e\u213a\u214a\u214c\u214d\u214f\u218a\u218b\u2ce5-\u2cea\u3190\u3191\ua828-\ua82b\u327f\ua836\ua837\ua839\uaa77-\uaa79\ufd40-\ufd4f\ufdcf\ufdfd-\ufdff\ufffc\ufffd\U00010877\U00010878\U00010ac8\U0001173f\U00011fd5-\U00011fdc\U00011fe1-\U00011ff1\U00016b3c-\U00016b3f\U00016b45\U0001bc9c\U0001e14f\U0001ecac\U0001ed2e\U0001f10d-\U0001f10f\U0001f12f\U0001f16f\U0001f1ad\u02c2-\u02c5\u02d2-\u02d7\u02de\u02df\u02e5-\u02eb\u02ed\u02ef-\u02ff\ua720\ua721\ua789\ua78a\uab5b\uab6a\uab6b\ufbb2-\ufbc2"
    r"\u2e00-\u2e7f"
    r"\u3001-\u3004\u3008-\u301f\u3020\u3030"
    r"\u3036\u3037\u303d-\u303f"
    r"\u4dc0-\u4dff"
    r"\ufe10-\ufe1f\ufe30-\ufe4f\ufe50-\ufe6f"
    r"\u0305"
    r"\U0001d300-\U0001d356"
    r"\U0001cf50-\U0001cfc3"
    r"\U0001d000-\U0001d0f5"
    r"\U0001d800-\U0001d9ff\U0001da37-\U0001da3a"
    r"\U0001da6d-\U0001da74\U0001da76-\U0001da83"
    r"\U0001da85-\U0001da8b"
    r"\U0001d100-\U0001d126\U0001d129-\U0001d164"
    r"\U0001d165\U0001d16a-\U0001d16c"
    r"\U0001d16e-\U0001d172"
    r"\U0001d183\U0001d184\U0001d18c-\U0001d1a9"
    r"\U0001d1ae-\U0001d1ea"
    r"\U0001d200-\U0001d241\U0001d245"
    r"\U0001f000-\U0001f02b\U0001f030-\U0001f093"
    r"\U0001f0a0-\U0001f0ae\U0001f0b1-\U0001f0bf"
    r"\U0001f0c1-\U0001f0cf\U0001f0d1-\U0001f0f5"
    r"\U0001f300-\U0001f5ff"
    r"\U0001f600-\U0001f6ff"
    r"\U0001f700-\U0001f7ff"
    r"\U0001f800-\U0001f9ff"
    r"\U0001fa00-\U0001faff"
    r"\U0001fb00-\U0001fbca]+"
)
MAX_DOCUMENTS = 50_000
MAX_DOC_BYTES = 1_048_576


class PrivateDataError(RuntimeError):
    """Raised when private training data cannot be loaded or used."""


def _tokens(text: str) -> list[str]:
    # NFKC-normalise so the same word written with composed vs
    # decomposed accents (café vs cafe + combining acute, common
    # across operating systems and copy-paste sources) and in
    # fullwidth forms (ｈｅｌｌｏ １２３, common from CJK input
    # methods) produces the same token as its ASCII spelling
    # instead of an unrelated feature. Compatibility folding keeps
    # the existing token rules: a fullwidth underscore folds to
    # "_" and stays a separator, and accents stay distinct
    # (café is not cafe).
    normalised = unicodedata.normalize(
        "NFKC",
        text.translate(_INVISIBLE_JOINERS).translate(
            _MODIFIER_APOSTROPHES
        ),
    ).casefold()
    # "İ" (U+0130) is the one character whose casefold, "i" plus
    # combining dot above (U+0307), does not recompose: the token
    # pattern then splits "İstanbul" into "i" + "stanbul", so the
    # same word in another case ("istanbul") matched nothing it
    # trained on. Fold that pair back to plain "i"; dotless "ı"
    # stays a distinct letter.
    normalised = unicodedata.normalize(
        "NFKC", normalised.replace("i\u0307", "i")
    )
    words = _TOKEN.findall(normalised)
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def _normalise_label(label: str) -> str:
    # The same class typed "Billing", "billing" and fullwidth
    # "ｂｉｌｌｉｎｇ" (or with doubled spaces) is one label, not
    # three: treated as distinct, each variant starves below the
    # holdout minimum and the load rejects data that is really
    # fine, while fit() splits one class's evidence across
    # phantom labels. Fold labels the way text is folded -- NFKC,
    # casefold, dotted-I pair, invisible joiners, collapsed
    # whitespace -- while accents stay distinct (café is not cafe).
    # The word separator is formatting the same way: a folder
    # named "customer_support", a spreadsheet's
    # "customer-support" and prose "customer support" are one
    # class, so separator runs fold to one space -- including
    # the Unicode dashes word processors substitute for the
    # hyphen, the dot/slash of config keys and paths, the
    # colon/pipe/backslash of namespaced keys, delimited
    # exports and Windows paths, the fraction/division
    # slash and middle-dot/bullet look-alikes of slash and
    # dot, the semicolon/comma of delimited exports and
    # lists, the katakana-middle-dot, hyphenation-point
    # and triangular/hyphen-bullet look-alikes, the
    # plus/ampersand of tag and team-name spellings, the
    # at-sign/hash of handle and channel spellings, the
    # remaining slash look-alikes, the tilde/asterisk/
    # equals/percent/dollar/exclamation/question/caret
    # joiners, quote/bracket wrappers, the rule-delayed,
    # caret-insertion, rising-diagonal and triple-plus
    # look-alikes, the operator spellings (long division,
    # double plus, asterism, asterisk/star operators,
    # multiplication sign, box diagonal), and the bar/tie
    # look-alikes (broken bar, double vertical line, light
    # vertical bar, character tie, undertie, inverted
    # undertie), the division/multiply/dot operators
    # (division sign, multiplication X forms, low asterisk,
    # bullet and dot operators), the typographic marks
    # (dagger, double dagger, section sign, pilcrow, per
    # mille, reference mark), the currency/sign marks
    # (cent, pound, currency sign, yen, euro, copyright,
    # registered, degree, per ten thousand), and the math
    # relation operators (not equal, less/greater-or-equal,
    # almost equal, infinity, square root, plus-minus,
    # minus-or-plus, tilde operator), the arrows (left/up/
    # right/down, left-right, rightwards double, long and
    # heavy wide-headed rightwards, right-pointing
    # triangle), the star/suit/shape/check marks
    # (black/white star, heart/diamond/club/spade suits,
    # black square/circle, check and ballot marks), the
    # remaining arrows (up-down, diagonals, double and
    # long leftwards/left-right), the remaining
    # geometric shapes (white/small squares, up/down/left
    # triangles, diamonds, white circle), the patterned
    # squares and rectangles (rounded/containing/filled
    # squares, white and vertical rectangles,
    # parallelograms), and the small triangles, pointers,
    # diamonds and circles (up/right/down/left small
    # triangles, right/left pointers, containing diamond,
    # fisheye, lozenge, dotted/filled circle, bullseye), the
    # black rectangle, white right-pointing triangle, black
    # right-pointing pointer and half/inverse/quadrant
    # circles, and the corner triangles, white bullet,
    # half/quadrant squares and circles, dotted/half
    # triangles, large circle and medium squares, the
    # miscellaneous symbols (weather, status, chess,
    # music and warning marks), the dingbats
    # (checklist, rating and ornament marks), the
    # braille patterns, the supplemental arrows, the
    # supplemental mathematical operators, the
    # miscellaneous symbols and arrows, the
    # supplemental punctuation, and the punctuation
    # and symbol separators of the CJK symbols block
    # (its letter-like iteration/closing marks,
    # numerals and tone marks stay), the Yijing
    # hexagram symbols, and the vertical, CJK
    # compatibility and small-form presentation
    # variants (their combining half marks and
    # variation selectors stay), the Tai Xuan Jing
    # symbols (the counting rod numerals after them
    # and the letter-like enclosed/compatibility CJK
    # forms stay), and the standalone musical
    # symbols (their combining marks and format
    # controls stay), the standalone ancient Greek
    # musical notation symbols (their combining
    # duration marks stay), and the mahjong tiles,
    # domino tiles and playing cards (the enclosed
    # alphanumeric forms after them stay), the
    # miscellaneous symbols and pictographs,
    # skin-tone modifiers included (the enclosed
    # ideographic forms before them stay), and the
    # emoticons, ornamental dingbats and transport
    # and map symbols, the alchemical symbols, the
    # geometric shapes extended, the supplemental
    # arrows-C, the supplemental symbols-A and
    # symbols-B, and the block, shade and chevron
    # symbols for legacy computing (their segmented
    # digits stay, as do the enclosed alphanumeric
    # and ideographic forms), the Byzantine musical
    # symbols, and the standalone Sutton SignWriting
    # symbols and punctuation (their combining head,
    # fill and rotation modifiers stay), the
    # miscellaneous technical symbols, the
    # standalone Znamenny neumes (their combining
    # marks and modifiers stay), the mathematical
    # operators, the box drawing symbols, the
    # control pictures and optical character
    # recognition symbols, the block elements, the
    # arrows, the currency symbols (the rupee
    # sign stays, as it expands to letters),
    # the CJK strokes, the ideographic
    # description characters, the Yi
    # radicals, and the CJK radicals
    # supplement (the mother and simplified
    # turtle radicals stay, as they expand
    # to ideographs), the standalone
    # Phaistos Disc signs (their combining
    # oblique stroke stays), the modifier
    # tone letters (the modifier letters
    # after them stay), the ancient symbols,
    # and the Aegean separators, check mark
    # and weight and measure signs (the
    # Aegean numbers between them stay),
    # the ancient Greek number-block symbols
    # (the acrophonic and fraction number
    # forms around them stay), and the
    # Ethiopic punctuation marks (the
    # Ethiopic letters, digits and combining
    # marks around them stay), the Siddham
    # punctuation marks (the Siddham letters
    # and combining marks around them stay),
    # and the Samaritan punctuation marks
    # (the Samaritan letters and combining
    # marks around them stay), the Syriac
    # punctuation marks (the Syriac
    # letters, combining marks and
    # abbreviation mark around them stay),
    # and the NKo punctuation marks (the
    # NKo letters, digits and combining
    # marks around them stay), the
    # Armenian punctuation marks (the
    # Armenian letters and modifier letter
    # around them stay), the Hebrew
    # punctuation marks (the Hebrew
    # letters, combining marks and
    # ligatures around them stay), the
    # Tibetan punctuation marks (the
    # Tibetan letters, combining marks,
    # digits and symbols around them
    # stay), the Mongolian
    # punctuation marks (the Mongolian
    # letters, digits and combining
    # marks around them stay), the
    # remaining Tibetan punctuation marks
    # (the Tibetan letters, combining
    # marks, digits and symbols around
    # them stay), and the Khmer
    # punctuation marks (the Khmer
    # letters, combining marks, digits,
    # modifier letter and currency symbol
    # around them stay), the Myanmar
    # punctuation marks (the Myanmar
    # letters, combining marks, digits
    # and symbols around them stay), and
    # the Philippine punctuation marks
    # (the Philippine letters and
    # combining marks around them stay),
    # the Thai punctuation marks (the Thai
    # letters, combining marks, digits and
    # currency symbol around them stay),
    # and the Balinese punctuation marks
    # (the Balinese letters, combining
    # marks, digits and musical symbols
    # around them stay), the remaining
    # Balinese punctuation marks (the
    # Balinese letters, combining marks,
    # digits and musical symbols around
    # them stay), and the Buginese and
    # Limbu punctuation marks (the
    # Buginese and Limbu letters and
    # combining marks, and the Limbu
    # digits and symbol, around them
    # stay), the Batak punctuation marks
    # (the Batak letters and combining
    # marks around them stay), and the
    # Lepcha punctuation marks (the
    # Lepcha letters, combining marks and
    # digits around them stay), the
    # Ol Chiki punctuation marks (the
    # Ol Chiki letters and digits around
    # them stay), the Cham
    # punctuation marks (the Cham
    # letters, combining marks and digits
    # around them stay), the Kayah Li
    # punctuation marks (the Kayah Li
    # letters, combining marks and digits
    # around them stay), and the Javanese
    # punctuation marks (the Javanese
    # letters, combining marks and digits
    # around them stay), the Rejang
    # section mark (the Rejang letters
    # and combining marks around it
    # stay), and the Tai Viet punctuation
    # marks (the Tai Viet letters,
    # combining marks and modifier letter
    # around them stay), the Meetei Mayek
    # punctuation marks (the Meetei Mayek
    # letters, combining marks, digits
    # and modifier letters around them
    # stay), and the Phags-Pa punctuation
    # marks (the Phags-Pa letters around
    # them stay), the Saurashtra
    # punctuation marks (the Saurashtra
    # letters, combining marks and digits
    # around them stay), and the Tai Tham
    # punctuation marks (the Tai Tham
    # letters, combining marks, digits and
    # modifier letter around them stay),
    # the Sundanese Supplement punctuation
    # marks (the Sundanese letters,
    # combining marks and digits around
    # them stay), and the Vedic Extensions
    # punctuation mark (the Vedic letters
    # and combining marks around it stay),
    # the Mongolian Supplement punctuation
    # marks (the Mongolian letters,
    # combining marks and digits around
    # them stay), and the Kawi punctuation
    # marks (the Kawi letters, combining
    # marks and digits around them stay),
    # the Tamil Supplement punctuation mark
    # (the Tamil fractions, currency signs,
    # other signs, letters and digits
    # around it stay), the Cuneiform
    # punctuation marks (the Cuneiform
    # numeric signs and syllabic signs
    # around them stay), the Cypro-Minoan
    # punctuation marks (the Cypro-Minoan
    # sign U+12FF0 around them stays),
    # the Mro punctuation marks (the Mro
    # letters and digits around them stay),
    # the Makasar punctuation marks (the
    # Makasar letters and combining marks
    # around them stay), the Medefaidrin
    # punctuation marks (the Medefaidrin
    # letters and digits around them stay),
    # the Adlam punctuation marks (the
    # Adlam letters, combining marks and
    # digits around them stay), and the
    # Duployan punctuation mark (the
    # Duployan letters, combining marks
    # and sign around it stay),
    # the Bassa Vah punctuation mark
    # (the Bassa Vah letters and
    # combining marks around it stay),
    # the Pahawh Hmong punctuation marks
    # (the Pahawh Hmong letters,
    # combining marks, modifier letters,
    # signs and digits around them
    # stay), the Ugaritic punctuation
    # mark (the Ugaritic letters around
    # it stay), the Old Persian
    # punctuation mark (the Old Persian
    # signs and number signs around it
    # stay), the Caucasian Albanian
    # punctuation mark (the Caucasian
    # Albanian letters around it stay),
    # the Imperial Aramaic punctuation
    # mark (the Imperial Aramaic letters
    # and numbers around it stay), the
    # Phoenician punctuation mark (the
    # Phoenician letters and numbers
    # around it stay), and the Lydian
    # punctuation mark (the Lydian
    # letters around it stay), the
    # Kharoshthi punctuation marks
    # (the Kharoshthi letters,
    # combining marks and digits around
    # them stay), and the Manichaean
    # punctuation marks (the Manichaean
    # letters, sign, combining marks and
    # numbers around them stay), the
    # Old South Arabian punctuation
    # mark (the Old South Arabian
    # letters and numbers around it
    # stay), and the Avestan
    # punctuation marks (the Avestan
    # letters around them stay), the
    # Psalter Pahlavi punctuation
    # marks (the Psalter Pahlavi
    # letters and numbers around them
    # stay), the Yezidi
    # punctuation mark (the Yezidi
    # letters and combining marks
    # around it stay), the Sogdian
    # punctuation marks (the Sogdian
    # letters, combining marks and
    # numbers around them stay), the
    # Old Uyghur punctuation marks (the
    # Old Uyghur letters and combining
    # marks around them stay), the
    # Brahmi punctuation marks (the
    # Brahmi letters, combining marks
    # and numbers around them stay),
    # the Kaithi punctuation marks
    # (the Kaithi letters, combining
    # marks and number sign around them
    # stay), the Chakma punctuation
    # marks (the Chakma letters,
    # combining marks and digits around
    # them stay), the Mahajani
    # punctuation marks (the Mahajani
    # letters and combining marks around
    # them stay), the Sharada
    # punctuation marks (the Sharada
    # letters, combining marks and
    # digits around them stay), and the
    # Khojki punctuation marks (the
    # Khojki letters and combining marks
    # around them stay), the Multani
    # punctuation mark (the Multani
    # letters around it stay), and the
    # Newa punctuation marks (the Newa
    # letters, combining marks and
    # digits around them stay), the
    # Tirhuta punctuation mark (the
    # Tirhuta letters, combining marks
    # and digits around it stay), the
    # Modi punctuation marks (the
    # Modi letters, combining marks and
    # digits around them stay), the
    # Takri punctuation mark (the
    # Takri letters, combining marks
    # and digits around it stay), the
    # Ahom punctuation marks (the
    # Ahom letters, combining marks,
    # digits and numbers around them
    # stay), the Dogra punctuation
    # mark (the Dogra letters and
    # combining marks around it stay),
    # the Dives Akuru punctuation
    # marks (the Dives Akuru letters,
    # combining marks and digits
    # around them stay), the
    # Nandinagari punctuation mark
    # (the Nandinagari letters and
    # combining marks around it stay),
    # the Zanabazar punctuation
    # marks (the Zanabazar letters and
    # combining marks around them
    # stay), the Soyombo punctuation
    # marks (the Soyombo letters,
    # including the pluta between them,
    # and combining marks around them
    # stay), and the Devanagari
    # Extended-A punctuation marks (the
    # Devanagari letters and combining
    # marks around them stay), the
    # Bhaiksuki punctuation marks (the
    # Bhaiksuki letters, combining marks
    # and digits around them stay), and
    # the Marchen punctuation marks (the
    # Marchen letters and combining
    # marks around them stay), the Old
    # Chinese punctuation mark (the
    # iteration and combining marks
    # around it stay), the inverted
    # punctuation marks (the ordinal
    # indicators, superscript numbers
    # and micro sign around them stay),
    # the Hebrew maqaf and paseq
    # punctuation marks (the Hebrew
    # points and letters around them
    # stay), and the Hebrew sof pasuq
    # and nun hafukha punctuation marks
    # (the Hebrew points and marks
    # around them stay), the Arabic per
    # mille, per ten thousand, comma
    # and date separator punctuation
    # marks
    # (the Arabic math, currency and
    # verse signs around them stay), and
    # the Arabic semicolon, end of text,
    # triple dot and question punctuation
    # marks (the Arabic combining marks,
    # letter mark and letters around
    # them stay), the Arabic percent,
    # decimal separator, thousands
    # separator, five pointed star and
    # full stop punctuation marks (the
    # Arabic digits and letters around
    # them stay), and the Mandaic
    # punctuation and Devanagari danda,
    # double danda and abbreviation sign
    # punctuation marks (the Mandaic and
    # Devanagari marks, digits and
    # letters around them stay), the
    # Bengali, Gurmukhi and Gujarati
    # abbreviation sign punctuation
    # marks (the Bengali, Gurmukhi and
    # Gujarati letters, marks, digits
    # and currency sign around them
    # stay), and the Telugu and Kannada
    # siddham, Sinhala kunddaliya and
    # Georgian paragraph separator
    # punctuation marks (the Telugu,
    # Kannada, Sinhala and Georgian
    # Georgian letters, marks and fraction
    # digits around them stay), the
    # Canadian syllabics hyphen and full
    # stop, Ogham feather and reversed
    # feather, and Runic single, multiple
    # and cross punctuation marks (the
    # Canadian syllabics, Ogham and Runic
    # letters, signs and number around
    # them stay), and the double low line
    # and reversed prime punctuation
    # marks (the caret and combining
    # marks around them stay), the caret
    # and interrobang punctuation marks
    # (the reversed semicolon, modifier
    # letter and combining marks around
    # them stay), and the left and right
    # square bracket with quill, Tironian
    # sign et, reversed pilcrow sign and
    # black leftwards and rightwards
    # bullet punctuation marks (the
    # reversed semicolon, close up, two
    # asterisks aligned vertically and
    # swung dash punctuation marks around
    # them stay), the reversed semicolon,
    # close up and two asterisks aligned
    # vertically punctuation marks (the
    # commercial minus sign and swung dash
    # punctuation marks around them stay),
    # and the swung dash, flower
    # punctuation mark and three dot
    # punctuation marks (the commercial
    # minus sign and four dot punctuation
    # marks around them stay), the four,
    # five and two dot punctuation marks
    # (the commercial minus sign and four
    # dot mark punctuation marks around
    # them stay), and the four dot mark,
    # dotted cross, tricolon and vertical
    # four dots punctuation marks (the
    # commercial minus sign and Coptic
    # punctuation marks around them stay),
    # the Coptic old Nubian full stop,
    # direct question mark, indirect
    # question mark and verse divider
    # punctuation marks (the Coptic
    # fraction one half and Coptic full
    # stop and morphological divider
    # punctuation marks around them stay),
    # and the Coptic full stop, Coptic
    # morphological divider, Tifinagh
    # separator mark and katakana-hiragana
    # double hyphen punctuation marks (the
    # Coptic fraction one half and Lisu
    # punctuation marks around them stay),
    # the Lisu punctuation comma and Lisu
    # punctuation full stop marks (the
    # Slavonic asterisk, Cyrillic kavyka
    # and Bamum punctuation marks around
    # them stay), and the Vai comma, Vai
    # full stop and Vai question mark
    # punctuation marks (the Slavonic
    # asterisk, Cyrillic kavyka and Bamum
    # punctuation marks around them stay),
    # the Slavonic asterisk and Cyrillic
    # kavyka punctuation marks (the Bamum
    # semicolon, Bamum question mark and
    # Devanagari punctuation marks around
    # them stay), and the Bamum njaemli,
    # Bamum full stop, Bamum colon and
    # Bamum comma punctuation marks (the
    # Bamum semicolon, Bamum question
    # mark and Devanagari punctuation
    # marks around them stay), the Bamum
    # semicolon and Bamum question mark
    # punctuation marks (the ornate left
    # and right parenthesis punctuation
    # marks around them stay), and the
    # Devanagari sign pushpika,
    # Devanagari gap filler, Devanagari
    # caret and Devanagari sign siddham
    # punctuation marks (the Devanagari
    # headstroke and Jain om letters and
    # the ornate parenthesis punctuation
    # marks around them stay), the ornate
    # left and right parenthesis
    # punctuation marks, the last unfolded
    # punctuation marks (the commercial
    # minus sign and Coptic fraction one
    # half stay), and the remaining
    # currency symbols that do not expand
    # through NFKC to letters (the rupee
    # sign and rial sign, which do
    # expand, stay), the Cyrillic
    # thousands sign and Armenian eternity
    # signs (the Arabic other symbols
    # around them stay), and the Arabic
    # poetic verse, misra, rub el hizb,
    # sajdah and Sindhi ampersand and
    # postposition other symbols (the Nko
    # and Bengali other symbols around
    # them stay), the Nko symbol oo
    # dennen, Bengali isshar and Oriya
    # isshar other symbols (the Tamil
    # other symbols around them stay),
    # and the Tamil day, month, year,
    # debit, credit, as above and number
    # sign other symbols (the Telugu and
    # Malayalam other symbols around
    # them stay), the Telugu sign tuumu,
    # Malayalam sign para and Malayalam
    # date mark other symbols (the
    # Tibetan other symbols around them
    # stay), the Tibetan mark gter yig
    # mgo other symbols (the remaining
    # Tibetan other symbols around them
    # stay), the Tibetan caret, logotype
    # and astrological sign other
    # symbols (the remaining Tibetan
    # other symbols around them stay),
    # the Tibetan rdel dkar and rdel nag
    # sign other symbols (the remaining
    # Tibetan other symbols around them
    # stay), the Tibetan bsdus, caret and
    # che mgo mark other symbols (the
    # remaining Tibetan other symbols
    # around them stay), the Tibetan
    # ku ru kha other symbols (the
    # remaining Tibetan other symbols
    # around them stay), the Tibetan
    # cantillation, dril bu and rdo rje
    # other symbols (the Tibetan symbol
    # padma gdan combining mark and the
    # remaining Tibetan other symbols
    # around them stay), and the Tibetan
    # rdo rje rgya gram, phur pa and nor
    # bu other symbols (the remaining
    # Tibetan other symbols around them
    # stay), the Tibetan rdel nag sign
    # other symbols (the remaining other
    # symbols around them stay), and the
    # svasti sign other symbols (the
    # remaining other symbols around them
    # stay), the Myanmar shan symbol
    # other symbols (the remaining other
    # symbols around them stay), the
    # Ethiopic tonal mark other symbols
    # (the remaining other symbols around
    # them stay), the Canadian chi and
    # Limbu loo other symbols (the
    # remaining other symbols around them
    # stay), the New Tai Lue sign
    # other symbols (the remaining other
    # symbols around them stay), the
    # Khmer koet other symbols (the
    # remaining other symbols around them
    # stay), the Khmer roc other
    # symbols (the remaining other symbols
    # around them stay), the Balinese
    # musical dong-dang gede other symbols
    # (the remaining other symbols around
    # them stay), the Balinese musical
    # hand other symbols (the remaining
    # other symbols around them stay), the
    # letterlike centre-line ounce other
    # symbols (the NFKC-expanding letterlike
    # forms and the remaining other symbols
    # around them stay), the letterlike
    # inverted-ohm samaritan-source other
    # symbols (the NFKC-expanding letterlike
    # forms and the remaining other symbols
    # around them stay), the turned digit
    # other symbols (the parenthesized and
    # circled letter forms and the remaining
    # other symbols around them stay), the
    # Coptic symbol mi-ro shima-sima
    # other symbols (the CJK and Kangxi
    # radical forms and the remaining other
    # symbols around them stay), the
    # ideographic annotation linking-reverse
    # other symbols (the enclosed CJK and
    # Korean forms and the remaining other
    # symbols around them stay), the
    # Syloti Nagri poetry mark other
    # symbols (the North Indic mark forms
    # and the remaining other symbols
    # around them stay), the Korean
    # standard symbol other symbol (the
    # enclosed CJK and Korean forms and
    # the remaining other symbols around
    # it stay), the North Indic
    # quarter-placeholder-quantity mark
    # other symbols (the Myanmar Aiton
    # symbol forms and the remaining other
    # symbols around them stay), the
    # Myanmar symbol Aiton other symbols
    # (the Arabic ligature forms and the
    # remaining other symbols around them
    # stay), the Arabic ligature
    # other symbols (the Arabic ligature
    # letter forms, the rial sign and the
    # remaining other symbols around them
    # stay), the object replacement and
    # replacement character other symbols
    # (the Palmyrene fleuron forms and the
    # remaining other symbols around them
    # stay), the Palmyrene fleuron
    # other symbols (the Manichaean sign
    # ud form and the remaining other
    # symbols around them stay), the
    # Manichaean sign ud and Ahom symbol
    # vi other symbols (the Tamil sign
    # forms and the remaining other
    # symbols around them stay), and the
    # Tamil sign other symbols (the
    # Pahawh Hmong sign forms and the
    # remaining other symbols around
    # them stay), the Pahawh Hmong sign
    # other symbols (the Duployan sign
    # form and the remaining other
    # symbols around them stay), and the
    # Duployan sign o with cross, Nyiakeng
    # Puachue Hmong circled ca, Indic
    # Siyaq placeholder and Ottoman Siyaq
    # marratan other symbols (the circled
    # zero with slash form and the
    # remaining other symbols around
    # them stay), the circled zero with
    # slash, circled anticlockwise arrow,
    # circled dollar sign with overlaid
    # backslash and copyleft other symbols
    # (the negative circled letter forms
    # and the remaining other symbols
    # around them stay), and the circled
    # human figure and mask work other
    # symbols (the negative circled letter
    # forms and the remaining other
    # symbols around them stay), the
    # fullwidth broken bar and halfwidth
    # light vertical, black square and
    # white circle forms folding through
    # NFKC to their separator targets
    # (the fullwidth macron and not sign
    # forms stay), and the standalone
    # spacing modifier symbols (the
    # modifier letters, the combining-
    # accent expansions and the Greek
    # lower numeral sign around them
    # stay), the Latin modifier symbols
    # (the modifier and Latin letters
    # and the Greek lower numeral sign
    # around them stay), and the Arabic
    # presentation-form symbols (the
    # Arabic letters, the Arabic raised
    # round dot and the Greek lower
    # numeral sign around them stay).
    # A
    # label of only separators is no label at all, and a
    # joined spelling ("coop") stays distinct from a separated
    # one ("co op").
    normalised = unicodedata.normalize(
        "NFKC",
        label.translate(_INVISIBLE_JOINERS).translate(
            _MODIFIER_APOSTROPHES
        ),
    ).casefold()
    normalised = unicodedata.normalize(
        "NFKC", normalised.replace("i\u0307", "i")
    )
    return _LABEL_SEPARATORS.sub(" ", normalised).strip()


def _require_usable_words(text: str, where: str) -> None:
    # A punctuation-only document passes a non-empty check but
    # contributes no features: it only inflates its label's prior,
    # and if it lands in the holdout the demo dies mid-report on
    # the empty-input predict guard. Name it at load time instead.
    if not _tokens(text):
        raise PrivateDataError(
            f"{where}: text contains no usable words to train on"
        )


def _require_doc_size(text: str, where: str) -> None:
    # The folder loader refuses a document file over
    # MAX_DOC_BYTES, but a .jsonl or .csv record carried
    # no cap at all: one multi-megabyte text trained
    # happily through those formats while the same
    # document in a folder was refused as too large.
    # The cap is on the document, not the container.
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        # A lone surrogate (a "\ud800" escape in a jsonl
        # record, or a record handed straight to fit)
        # is not encodable text: it leaked a raw encode
        # error here instead of the loader verdict a
        # non-UTF-8 document already takes.
        raise PrivateDataError(
            f"{where}: text must be valid UTF-8"
        ) from exc
    if size > MAX_DOC_BYTES:
        raise PrivateDataError(f"{where}: document too large")


def _require_encodable_label(label: str, where: str) -> None:
    # A label carrying a lone surrogate -- a "\ud800"
    # escape in a jsonl record, a label folder whose
    # name is not valid UTF-8 on disk, a record handed
    # straight to fit -- loaded and trained happily,
    # then poisoned every later step that encodes it:
    # the holdout hash, the weights and the report
    # write all died on it after training. Refuse it
    # where it enters, with the loader verdict.
    try:
        label.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PrivateDataError(
            f"{where}: label must be valid UTF-8"
        ) from exc


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A record repeating a key keeps only the last value under a
    # plain decode, so part of the supplied document would vanish
    # silently, as in the other Gravion loaders.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"record repeats key: {key}")
        decoded[key] = value
    return decoded


def _jsonl_lines(path: Path):
    # Stream line by line: reading the whole file and
    # splitting it held two full copies before the
    # document cap could refuse an oversized source.
    try:
        with path.open(encoding="utf-8-sig") as handle:
            yield from handle
    except UnicodeError as exc:
        # As with a non-UTF-8 csv or folder document:
        # the loader verdict, not a raw decode error.
        raise PrivateDataError("jsonl must be valid UTF-8") from exc
    except OSError as exc:
        raise PrivateDataError(f"jsonl could not be read: {exc}") from exc


def _append_document(
    documents: list[dict[str, str]], document: dict[str, str]
) -> None:
    # The count cap is enforced as each document lands, not
    # after the whole source is loaded: checking only at the
    # end read an unbounded jsonl/csv/folder fully into
    # memory before refusing it, and a malformed tail past
    # the cap reported its own error instead of the cap the
    # source had already crossed.
    documents.append(document)
    if len(documents) > MAX_DOCUMENTS:
        raise PrivateDataError(
            f"too many documents (max {MAX_DOCUMENTS})"
        )


def load_private_documents(source: str | Path) -> list[dict[str, str]]:
    """Load labelled documents from a local folder, .jsonl or .csv."""
    if not isinstance(source, (str, os.PathLike)) or not isinstance(
        os.fspath(source), str
    ):
        # A non-path source is a caller error: name it
        # with the private-data verdict instead of
        # leaking a raw TypeError from Path(), as the
        # dataset loader names its non-path argument.
        raise PrivateDataError("Private data source must be a string or path")
    path = Path(source)
    documents: list[dict[str, str]] = []
    if path.is_dir():
        # The named source tree is the boundary of what
        # trains: a symlinked label folder or document
        # resolving outside it silently trained on files
        # the source never named (an extracted archive can
        # carry such a link), so refuse escapes instead of
        # following them. Links resolving inside the tree
        # stay usable, and the source itself may be a link.
        source_root = path.resolve()
        for label_dir in sorted(p for p in path.iterdir() if p.is_dir()):
            if source_root not in label_dir.resolve().parents:
                raise PrivateDataError(
                    "label folder resolves outside the source "
                    f"directory: {label_dir}"
                )
            label = _normalise_label(label_dir.name)
            if not label:
                continue
            _require_encodable_label(label, f"label folder {label_dir}")
            for doc in sorted(label_dir.iterdir()):
                if doc.suffix.casefold() not in {".txt", ".md"} or not doc.is_file():
                    continue
                if source_root not in doc.resolve().parents:
                    raise PrivateDataError(
                        "document resolves outside the source "
                        f"directory: {doc}"
                    )
                if doc.stat().st_size > MAX_DOC_BYTES:
                    raise PrivateDataError(f"document too large: {doc}")
                try:
                    # utf-8-sig, as the .jsonl and .csv
                    # loaders read: a BOM-saved document
                    # kept its BOM glued to the first word,
                    # and a non-UTF-8 document leaked a raw
                    # decode error instead of the loader
                    # verdict the csv path already gives.
                    text = doc.read_text(
                        encoding="utf-8-sig", errors="strict"
                    ).strip()
                except UnicodeError as exc:
                    raise PrivateDataError(
                        f"document must be valid UTF-8: {doc}"
                    ) from exc
                if text:
                    _require_usable_words(text, f"document {doc}")
                    _append_document(
                        documents, {"text": text, "label": label}
                    )
    elif path.is_file() and path.suffix.casefold() == ".jsonl":
        for number, line in enumerate(_jsonl_lines(path), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                record = json.loads(
                    line, object_pairs_hook=_reject_duplicate_keys
                )
            except RecursionError as exc:
                # A line nested past the decoder limit
                # must fail with the line verdict, not
                # leak a RecursionError, as in the
                # dataset and mistake loaders.
                raise PrivateDataError(
                    f"line {number}: invalid JSON"
                ) from exc
            except ValueError as exc:
                raise PrivateDataError(
                    f"line {number}: invalid JSON ({exc})"
                ) from exc
            if not isinstance(record, dict):
                raise PrivateDataError(f"line {number}: record must be an object")
            text, label = record.get("text"), record.get("label")
            if not isinstance(text, str) or not text.strip():
                raise PrivateDataError(f"line {number}: text must be non-empty")
            if not isinstance(label, str) or not _normalise_label(label):
                raise PrivateDataError(f"line {number}: label must be non-empty")
            _require_usable_words(text, f"line {number}")
            _require_doc_size(text.strip(), f"line {number}")
            _require_encodable_label(label, f"line {number}")
            _append_document(
                documents,
                {"text": text.strip(), "label": _normalise_label(label)},
            )
    elif path.is_file() and path.suffix.casefold() == ".csv":
        # The csv module refuses any field over its own
        # 128 KiB default with a raw _csv.Error, so a
        # document well inside MAX_DOC_BYTES crashed the
        # command with a traceback instead of training,
        # and an oversized one crashed instead of taking
        # the loader verdict. Raise the field limit to
        # the document cap for this read (restoring the
        # caller's limit after) and report any remaining
        # csv or decode failure as a loader error.
        previous_limit = csv.field_size_limit()
        csv.field_size_limit(max(previous_limit, MAX_DOC_BYTES))
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None or not {"text", "label"} <= set(
                    name.strip().casefold() for name in reader.fieldnames
                ):
                    raise PrivateDataError("csv must have text,label columns")
                # Normalise header spelling (" Text ", "LABEL") so row
                # lookups below find the columns the check just accepted.
                reader.fieldnames = [
                    name.strip().casefold() for name in reader.fieldnames
                ]
                # A repeated column ("text,Text,label") makes DictReader
                # keep only the last one, silently training on whichever
                # column happened to come second.
                repeated = sorted(
                    name
                    for name, count in Counter(reader.fieldnames).items()
                    if count > 1
                )
                if repeated:
                    raise PrivateDataError(
                        "csv repeats column(s): " + ", ".join(repeated)
                    )
                for number, row in enumerate(reader, 2):
                    if row.get(None):
                        raise PrivateDataError(
                            f"line {number}: more fields than the header row"
                        )
                    text = (row.get("text") or "").strip()
                    label = _normalise_label(row.get("label") or "")
                    if not text or not label:
                        raise PrivateDataError(
                            f"line {number}: text and label must be non-empty"
                        )
                    _require_usable_words(text, f"line {number}")
                    _require_doc_size(text, f"line {number}")
                    _append_document(
                        documents, {"text": text, "label": label}
                    )
        except csv.Error as exc:
            if "field larger than field limit" in str(exc):
                raise PrivateDataError(
                    "csv document too large: a field exceeds "
                    f"the {MAX_DOC_BYTES}-byte document cap"
                ) from exc
            raise PrivateDataError(f"csv could not be read: {exc}") from exc
        except UnicodeError as exc:
            raise PrivateDataError("csv must be valid UTF-8") from exc
        finally:
            csv.field_size_limit(previous_limit)
    else:
        raise PrivateDataError(
            "source must be a label-folder directory, .jsonl or .csv file"
        )
    if len(documents) > MAX_DOCUMENTS:
        raise PrivateDataError(f"too many documents (max {MAX_DOCUMENTS})")
    labels = {doc["label"] for doc in documents}
    if len(labels) < 2:
        raise PrivateDataError("need at least two labels to train a classifier")
    per_label = Counter(doc["label"] for doc in documents)
    thin = sorted(label for label, count in per_label.items() if count < 2)
    if thin:
        raise PrivateDataError(
            "each label needs at least 2 documents for a holdout split; "
            f"too few for: {', '.join(thin)}"
        )
    return documents


def _split(
    documents: list[dict[str, str]], holdout_fraction: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], int]:
    """Deterministic stratified split; near-duplicates never leak.

    A holdout document whose token set is >=0.9 similar to any train
    document moves back to train, so the surviving holdout measures
    generalisation, not memorisation.
    """
    if not 0 < holdout_fraction < 1:
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for doc in documents:
        by_label[doc["label"]].append(doc)
    train: list[dict[str, str]] = []
    holdout: list[dict[str, str]] = []
    for label in sorted(by_label):
        ordered = sorted(
            by_label[label],
            key=lambda d: hashlib.sha256(
                f"{seed}:{label}:{d['text']}".encode()
            ).hexdigest(),
        )
        count = max(1, round(len(ordered) * holdout_fraction))
        count = min(count, len(ordered) - 1)
        holdout.extend(ordered[:count])
        train.extend(ordered[count:])
    train_token_sets = [set(_tokens(d["text"])) for d in train]
    clean_holdout: list[dict[str, str]] = []
    moved = 0
    for doc in holdout:
        tokens = set(_tokens(doc["text"]))
        leaked = any(
            tokens
            and other
            and len(tokens & other) / len(tokens | other) >= 0.9
            for other in train_token_sets
        )
        if leaked:
            train.append(doc)
            moved += 1
        else:
            clean_holdout.append(doc)
    if not clean_holdout:
        raise PrivateDataError(
            "every holdout document leaked against training data; "
            "add more varied documents"
        )
    return train, clean_holdout, moved


class PrivateClassifier:
    """Sparse n-gram naive-Bayes classifier, trained fully locally."""

    def __init__(self) -> None:
        self.label_counts: Counter[str] = Counter()
        self.token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocabulary: set[str] = set()

    def fit(self, documents: list[dict[str, str]]) -> "PrivateClassifier":
        if isinstance(documents, (str, bytes, dict)):
            raise PrivateDataError(
                "documents must be a list of {'text', 'label'} records"
            )
        try:
            records = list(documents)
        except TypeError as exc:
            raise PrivateDataError(
                "documents must be a list of {'text', 'label'} records"
            ) from exc
        if len(records) > MAX_DOCUMENTS:
            # The loader refuses more than MAX_DOCUMENTS
            # documents, but records handed straight to
            # fit() carried no count cap at all: the cap
            # follows the training set, not its container.
            raise PrivateDataError(
                f"too many documents (max {MAX_DOCUMENTS})"
            )
        if not records:
            # An empty training set trained nothing yet
            # reported success, and an empty refit wiped
            # a trained model back to untrained: refuse
            # it before the swap below, so a failed
            # refit leaves the previous model intact,
            # as every other malformed record does.
            raise PrivateDataError(
                "at least one document is required to train "
                "a classifier"
            )
        # Validate every record before training on any of them, so
        # a malformed record cannot leave a half-trained model that
        # still answers predict() as if fit() had succeeded.
        cleaned: list[tuple[str, list[str]]] = []
        for number, doc in enumerate(records, 1):
            if not isinstance(doc, dict):
                raise PrivateDataError(
                    f"document {number}: record must be an object"
                )
            text, label = doc.get("text"), doc.get("label")
            if not isinstance(text, str) or not text.strip():
                raise PrivateDataError(
                    f"document {number}: text must be non-empty"
                )
            if not isinstance(label, str) or not _normalise_label(label):
                raise PrivateDataError(
                    f"document {number}: label must be non-empty"
                )
            _require_usable_words(text, f"document {number}")
            # The per-document cap likewise: an oversized
            # text refused by every loader trained happily
            # when handed straight to fit().
            _require_doc_size(text.strip(), f"document {number}")
            _require_encodable_label(label, f"document {number}")
            cleaned.append((_normalise_label(label), _tokens(text)))
        # Fit replaces, it does not accumulate: a second
        # fit on the same documents doubled every count,
        # and a fit on new documents kept the old labels
        # and vocabulary answering beside the new ones,
        # so the weights described a training set nobody
        # supplied. Build fresh counters and swap them in
        # only after validation, so a failed refit leaves
        # the previous model intact.
        label_counts: Counter[str] = Counter()
        token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        vocabulary: set[str] = set()
        for label, tokens in cleaned:
            label_counts[label] += 1
            for token in tokens:
                token_counts[label][token] += 1
                vocabulary.add(token)
        self.label_counts = label_counts
        self.token_counts = token_counts
        self.vocabulary = vocabulary
        return self

    def predict(self, text: str) -> str:
        total = sum(self.label_counts.values())
        if not total:
            raise PrivateDataError(
                "classifier has not been trained; call fit() first"
            )
        vocab = max(1, len(self.vocabulary))
        tokens = _tokens(text) if isinstance(text, str) else []
        if not tokens:
            # Empty or punctuation-only input has no evidence; a
            # silent prior-only label looks like a real routing
            # decision to the caller.
            raise PrivateDataError(
                "text contains no usable words to classify"
            )
        if not any(token in self.vocabulary for token in tokens):
            # Words the model never trained on carry no evidence
            # either; scoring them anyway returns whichever label
            # the priors and smoothing denominators favour, dressed
            # up as a routing decision.
            raise PrivateDataError(
                "text contains no words the classifier was trained on"
            )
        best_label, best_score = "", -math.inf
        for label in sorted(self.label_counts):
            counts = self.token_counts[label]
            denominator = sum(counts.values()) + vocab
            score = math.log(self.label_counts[label] / total)
            for token in tokens:
                score += math.log((counts.get(token, 0) + 1) / denominator)
            if score > best_score:
                best_label, best_score = label, score
        return best_label

    def to_weights(self) -> dict[str, Any]:
        """JSON weights in the Gravion sparse-classifier spirit."""
        return {
            "format": "gravion-private-classifier-v1",
            "labels": sorted(self.label_counts),
            "label_counts": dict(sorted(self.label_counts.items())),
            "token_counts": {
                label: dict(sorted(counts.items()))
                for label, counts in sorted(self.token_counts.items())
            },
            "parameters": sum(
                len(counts) for counts in self.token_counts.values()
            ),
        }


def train_private_demo(
    source: str | Path,
    *,
    holdout_fraction: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train locally on private data; return before/after report.

    No network access is used anywhere in this path: data is read
    from local files, training is in-process, and the report is a
    plain dict the caller may save locally.
    """
    # The split arguments take the same verdicts the
    # holdout split gives its own: a string or None
    # fraction leaked a raw TypeError from the range
    # comparison (and a Decimal NaN an InvalidOperation),
    # while a string, None or boolean seed silently
    # hashed as a different split identity and a huge
    # integer seed leaked the int-to-string digit limit,
    # instead of naming the caller error before any
    # document is read. Decimal and Fraction fractions
    # stay accepted, as the other gates accept them.
    if isinstance(holdout_fraction, bool) or not isinstance(
        holdout_fraction, (int, float, Decimal, Fraction)
    ):
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    if isinstance(holdout_fraction, float) and not math.isfinite(
        holdout_fraction
    ):
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    if isinstance(holdout_fraction, Decimal) and not holdout_fraction.is_finite():
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    if not 0 < holdout_fraction < 1:
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PrivateDataError("seed must be an integer")
    try:
        str(seed)
    except ValueError as exc:
        raise PrivateDataError("seed is too large") from exc
    documents = load_private_documents(source)
    train, holdout, moved = _split(documents, holdout_fraction, seed)
    majority = Counter(d["label"] for d in train).most_common(1)[0][0]
    before_correct = sum(1 for d in holdout if d["label"] == majority)
    model = PrivateClassifier().fit(train)
    predictions: list[str | None] = []
    for doc in holdout:
        try:
            predictions.append(model.predict(doc["text"]))
        except PrivateDataError:
            # No trained-on words: honestly unclassifiable, counted
            # incorrect below instead of crashing the whole report
            # or being scored on a prior-only guess.
            predictions.append(None)
    after_correct = sum(
        1 for doc, guess in zip(holdout, predictions) if guess == doc["label"]
    )
    per_label: dict[str, dict[str, Any]] = {}
    for label in sorted({d["label"] for d in holdout}):
        rows = [
            (doc, guess)
            for doc, guess in zip(holdout, predictions)
            if doc["label"] == label
        ]
        per_label[label] = {
            "support": len(rows),
            "correct": sum(1 for doc, guess in rows if guess == label),
        }
        per_label[label]["accuracy"] = round(
            per_label[label]["correct"] / len(rows), 4
        )
    return {
        "demo": "gravion-private-data-training",
        "network_used": False,
        "data_stays_local": True,
        "documents": len(documents),
        "labels": sorted({d["label"] for d in documents}),
        "train_documents": len(train),
        "holdout_documents": len(holdout),
        "leakage_moved_to_train": moved,
        "before": {
            "method": "majority-class baseline (no training)",
            "accuracy": round(before_correct / len(holdout), 4),
        },
        "after": {
            "method": "locally trained Gravion sparse n-gram classifier",
            "accuracy": round(after_correct / len(holdout), 4),
            "unclassifiable_holdout": sum(
                1 for guess in predictions if guess is None
            ),
            "per_label": per_label,
        },
        "weights": model.to_weights(),
        "honest_limits": (
            "Classifier over the labels you provide; not a free-text "
            "language model. Quality depends on labelled example count "
            "and variety. Data never leaves this machine in this demo."
        ),
    }
