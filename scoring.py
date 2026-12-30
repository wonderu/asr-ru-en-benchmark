"""Scores for Russian, English and mixed speech. Pure: no I/O.

* **WER**: wrong words over reference words, after normalisation (case, punctuation, ``ё``/``е``,
  hyphens, digits). An English word spelled as it sounds ("Сименс", listed in ``phrases.jsonl``)
  counts as correct here: the word was heard, and a glossary can fix the spelling.
* **Terms, Latin**: English terms of the phrase that came back as written in the reference.
* **Terms, heard**: the same, also accepting the spellings listed in ``phrases.jsonl``.
"""

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# One number or word written in two ways is one word: engines differ in taste, not in hearing.
_SAME = {
    **{"десять": "10", "третьей": "3"},
    **dict.fromkeys(("два", "две", "двух", "two"), "2"),
    **{"four": "4", "five": "5", "six": "6"},
    **{"okay": "ok", "theorized": "theorised", "travelers": "travellers", "traveling": "travelling"},
    **{"savannah": "savanna", "dragonflies": "dragon flies"},
}


def words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").replace("’", "'")
    folded = re.sub(r"\b3-?ей\b|\b3-?й\b", "3", folded)
    return " ".join(_SAME.get(w, w) for w in _WORD.findall(folded.replace("-", " "))).split()


def _find(needle: Sequence[str], hay: Sequence[str], start: int = 0) -> int:
    for i in range(start, len(hay) - len(needle) + 1):
        if list(hay[i : i + len(needle)]) == list(needle):
            return i
    return -1


def errors(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Word-level Levenshtein distance."""
    row = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        previous, row = row, [i]
        for j, h in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (r != h)))
    return row[-1]


def score(phrase: dict[str, Any], hypothesis: str) -> dict[str, int]:
    """Counts for one phrase: ``errors``, ``words``, ``terms``, ``latin``, ``heard``."""
    reference, raw = words(phrase["text"]), words(hypothesis)
    canonical, latin, heard = list(raw), 0, 0
    for term in phrase["terms"]:
        target, found = words(term["term"]), False
        for spelling in map(words, term["also"]):
            start = 0
            while (at := _find(spelling, canonical, start)) >= 0:
                canonical[at : at + len(spelling)] = target
                start, found = at + len(target), True
        as_written = _find(target, raw) >= 0
        latin += as_written
        heard += as_written or found
    return {
        "errors": errors(reference, canonical),
        "words": len(reference),
        "terms": len(phrase["terms"]),
        "latin": latin,
        "heard": heard,
    }
