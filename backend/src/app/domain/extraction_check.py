"""Does the extraction lose or invent numbers?

A parser bug can drop or mangle text without any error: the document is
ingested, and answers quietly miss what was lost. Numbers make the loss
measurable without a model: limits, values, dates and section codes are
what matters most in technical documents, and each one either is in the
chunks or is not.

The comparison works on sets, not counts: chunks overlap (fixed windows
repeat 15% of their neighbour) and a heading is repeated in its section's
chunks, so a number appearing more often in the chunks than on the page is
expected. A number that is missing from every chunk, or that the page does
not have at all, is not.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# A number as written in German technical text: 250, 0,73, 1.000, 3.2.1.
# A trailing full stop ends the sentence, not the number.
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# How many missing and added numbers are kept as examples: enough to find
# the spot in the PDF, small enough for the document row.
SAMPLE_SIZE = 20


def numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _ordered(values: set[str]) -> tuple[str, ...]:
    return tuple(sorted(values, key=lambda v: (len(v), v)))


@dataclass(frozen=True)
class NumberCheck:
    reference_count: int
    # Numbers of the text layer that no chunk contains.
    missing: tuple[str, ...]
    # Numbers in the chunks that the text layer does not contain, such as
    # two values joined into one.
    added: tuple[str, ...]

    @property
    def differing_share(self) -> float:
        """Missing and added numbers against the numbers of the text layer."""
        if self.reference_count == 0:
            return 0.0
        return (len(self.missing) + len(self.added)) / self.reference_count

    def to_json(self) -> dict[str, Any]:
        return {
            "missing_count": len(self.missing),
            "added_count": len(self.added),
            "missing": list(self.missing[:SAMPLE_SIZE]),
            "added": list(self.added[:SAMPLE_SIZE]),
        }


def check_numbers(reference_text: str, chunk_texts: Iterable[str]) -> NumberCheck:
    reference = numbers(reference_text)
    in_chunks: set[str] = set()
    for text in chunk_texts:
        in_chunks |= numbers(text)
    return NumberCheck(
        reference_count=len(reference),
        missing=_ordered(reference - in_chunks),
        added=_ordered(in_chunks - reference),
    )
