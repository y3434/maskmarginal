"""Exceptions raised by :mod:`maskmarginal`.

Every one of these replaces a bare ``assert`` in the originating study's notebook
code.  ``assert`` is removed by ``python -O``.  In a notebook that is harmless: the
notebook is run once, interactively, with assertions live.  In a library it is not.
``python -O`` on a library that guards truncation with ``assert`` silently scores a
truncated sequence and returns a number that looks exactly like a valid one.

Truncation is this harness's one genuinely dangerous failure mode, so it gets a real
exception and a required ``max_len``.
"""

from __future__ import annotations

__all__ = [
    "MaskMarginalError",
    "TruncatedSequenceError",
    "TokenizerContractError",
    "UnknownResidueError",
    "AlignmentUnavailableError",
    "NumberingUnavailableError",
    "CDR3ExtractionError",
]


class MaskMarginalError(Exception):
    """Base class for every error this package raises."""


class TruncatedSequenceError(MaskMarginalError):
    """A sequence did not survive tokenisation at the configured ``max_len``.

    Raised instead of returning a plausible-looking score for a sequence whose tail
    was silently discarded.  Carries the measured numbers so the caller can see how
    much headroom is needed.
    """

    def __init__(self, n_residues: int, n_scorable: int, max_len: int, label: str | None = None):
        self.n_residues = n_residues
        self.n_scorable = n_scorable
        self.max_len = max_len
        self.label = label
        who = f"{label!r}: " if label else ""
        super().__init__(
            f"{who}sequence has {n_residues} residues but only {n_scorable} survived "
            f"tokenisation at max_len={max_len}. It cannot be scored. Raise max_len to "
            f"at least {n_residues + 2} (residues + 2 special tokens)."
        )


class TokenizerContractError(MaskMarginalError):
    """The tokenizer does not emit exactly one token per residue plus two specials.

    Every quantity in this package assumes a one-token-per-residue vocabulary, because
    a masked marginal is defined per residue.  A BPE or sub-word tokenizer breaks that
    assumption without breaking any type, so it is checked and refused.
    """


class UnknownResidueError(MaskMarginalError):
    """A residue has no single-token id in this vocabulary (or maps to ``unk``)."""


class AlignmentUnavailableError(MaskMarginalError):
    """Biopython is required for gapped alignment and is not installed.

    Install the extra: ``pip install maskmarginal[alignment]``.
    """


class NumberingUnavailableError(MaskMarginalError):
    """``riot_na`` is required for exact numbering and is not installed.

    Install the extra: ``pip install maskmarginal[numbering]``.  Note that ``riot_na``
    carries a NON-COMMERCIAL licence; that is why it is not a hard dependency.
    """


class CDR3ExtractionError(MaskMarginalError):
    """CDR-H3 extraction failed and ``on_failure="raise"`` was requested."""

    def __init__(self, sequence: str, reason: str):
        self.sequence = sequence
        self.reason = reason
        super().__init__(f"CDR-H3 extraction failed ({reason}) for {sequence[:40]!r}...")
