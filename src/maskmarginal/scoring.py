"""Masked-marginal pseudo-log-likelihood, and differences of it.

**This module computes a measurement.  It does not predict binding.**  See the
package docstring for what the originating study measured and what happened.

The quantity
------------
For a sequence ``s`` of length ``L``, mask position ``i``, run the model, and read
``log p(s[i] | s_{-i})`` off the log-softmax.  Do that for every ``i``.  That vector is
:func:`sequence_logprobs`; its mean is the *pseudo-log-likelihood* :func:`pll`, and
``exp(-pll)`` is the *pseudo-perplexity* :func:`pseudo_perplexity`.

``pll`` is a **mean log probability**, not a perplexity.  The study kept it that way
deliberately (``scripts/make_notebook_13.py:1147-1156``): ΔPLL is a *difference* of
these, and differences of logs are what gets correlated.  Exponentiating first would
make ΔPLL a perplexity *ratio* in disguise and would change the rank order under any
monotone-but-nonlinear reweighting of the per-sequence means.

Two dtypes are load-bearing
---------------------------
``out`` is **float64** (``.double()``) and ``rows`` is **float32**.  This is not an
oversight to tidy up.  All 420 ``single_pos_marginal`` values in the study's golden CSV
are float32-exact while ``pll`` is not -- verified -- which is the signature of exactly
this pair of dtypes.  Widening ``rows`` to float64 would change the published numbers.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import TruncatedSequenceError
from .model import MaskedLMScorer

__all__ = [
    "sequence_logprobs",
    "pll",
    "pseudo_perplexity",
    "mean_pseudo_perplexity",
    "delta_pll",
    "score_variants",
    "single_substitution",
]


def sequence_logprobs(
    scorer: MaskedLMScorer,
    sequence: str,
    *,
    batch_size: int | None = None,
    keep_rows: bool = False,
    label: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``log p(true residue | rest)`` at every residue position, by masking each in turn.

    Reproduces ``scripts/make_notebook_13.py:1114-1145`` (``seq_logprobs``), with the
    study's globals taken from *scorer*, and with its ``return None, None`` on
    truncation replaced by :class:`~maskmarginal.errors.TruncatedSequenceError`.

    One batched forward pass per sequence when ``batch_size >= len(sequence)``.  The
    accumulation is vectorised deliberately: an earlier version in the study's notebook
    02 called ``.item()`` per residue, forcing a GPU->CPU sync at every position.

    Parameters
    ----------
    keep_rows:
        Also return the full log-softmax row at each masked position -- an
        ``(L, vocab)`` array.  Needed only by :func:`single_substitution`, which reads
        two entries out of one row.

    Returns
    -------
    ``(out, rows)``:
        ``out`` is ``(L,)`` **float64**.  ``rows`` is ``(L, vocab)`` **float32**, or
        ``None`` when ``keep_rows`` is false.  See the module docstring: do not widen
        ``rows``.

    Raises
    ------
    TruncatedSequenceError:
        If the sequence did not survive tokenisation at the scorer's ``max_len``.  The
        study returned ``(None, None)`` here and let the caller's ``assert`` fire;
        ``assert`` disappears under ``python -O``, which in a library means silently
        scoring a truncated sequence.
    """
    import torch

    bs = scorer.batch_size if batch_size is None else int(batch_size)
    ids, idx = scorer.spec.residue_positions(sequence, label=label)

    out = np.zeros(len(idx), dtype=np.float64)
    rows = None
    with torch.no_grad():
        for st in range(0, len(idx), bs):
            chunk = torch.tensor(idx[st : st + bs])
            b = ids.unsqueeze(0).repeat(len(chunk), 1).clone()
            rr = torch.arange(len(chunk))
            b[rr, chunk] = scorer.spec.mask_token_id
            lp = torch.log_softmax(scorer.model(input_ids=b.to(scorer.device)).logits, -1)
            out[st : st + len(chunk)] = (
                lp[rr, chunk, ids[chunk]].double().cpu().numpy()
            )
            if keep_rows:
                # Allocated from the logits' own last dimension rather than from
                # model.config.vocab_size: a PEFT-wrapped model proxies .config
                # through to its base and the two can disagree after resizing.
                if rows is None:
                    rows = np.zeros((len(idx), lp.shape[-1]), dtype=np.float32)
                rows[st : st + len(chunk)] = lp[rr, chunk].float().cpu().numpy()
    return out, rows


def pll(
    scorer: MaskedLMScorer,
    sequence: str,
    *,
    batch_size: int | None = None,
    label: str | None = None,
) -> float:
    """Whole-sequence masked-marginal **mean log probability**.

    Reproduces ``scripts/make_notebook_13.py:1147-1157``.  Exactly
    ``sequence_logprobs(...)[0].mean()``, which is asserted bitwise in the tier-4
    property tests.

    Note the name: this is a *mean* log probability, not a *sum*.  Some of the
    literature calls the sum the PLL.  The study used the mean, because its sequences
    are near-equal length and the mean is what its ΔPLL differences were taken of; the
    two differ by a factor of ``L`` and would give different ΔPLL whenever lengths
    differ.  The harness reports ``n_positions`` alongside so the sum is recoverable.
    """
    lp, _ = sequence_logprobs(
        scorer, sequence, batch_size=batch_size, label=label
    )
    return float(lp.mean())


def pseudo_perplexity(
    scorer: MaskedLMScorer,
    sequence: str,
    *,
    batch_size: int | None = None,
    label: str | None = None,
) -> float:
    """``exp(-pll)`` for one sequence."""
    return float(np.exp(-pll(scorer, sequence, batch_size=batch_size, label=label)))


def mean_pseudo_perplexity(
    scorer: MaskedLMScorer,
    sequences: Sequence[str],
    *,
    batch_size: int | None = None,
) -> float:
    """The mean over *sequences* of each sequence's own ``exp(-mean log p)``.

    Reproduces ``scripts/make_notebook_13.py:1159-1163`` (``mean_ppl``), which was the
    study's early-stopping criterion.

    This is the mean of the per-sequence perplexities, **not** the perplexity of the
    pooled log probabilities.  The two are different numbers (Jensen); the study used
    this one, so this one is what reproduces it.  The model is put in eval mode first,
    as the study did.
    """
    scorer.model.eval()
    return float(
        np.mean(
            [
                np.exp(-pll(scorer, s, batch_size=batch_size, label=f"seq[{i}]"))
                for i, s in enumerate(sequences)
            ]
        )
    )


def delta_pll(variant_pll: float, parent_pll: float) -> float:
    """``variant_pll - parent_pll``.

    Trivial by design.  It exists as a named function so that the subtraction has one
    definition and so this docstring has somewhere to live:

    ΔPLL is computed **by subtraction from the parent's already-computed pll**, never
    re-derived from a second pass over the parent.  That was verified to reconstruct
    the study's published ΔPLL bitwise across all 420 golden rows, maximum absolute
    difference exactly ``0.0``.  Re-deriving would introduce a second rounding of the
    parent and break that.

    A parent compared against itself therefore gives exactly ``0.0``.
    """
    return float(variant_pll) - float(parent_pll)


def single_substitution(
    parent_rows: np.ndarray,
    position1: int,
    wild_type: str,
    mutant: str,
    residue_ids: Mapping[str, int],
) -> float:
    """The single-position masked marginal for one substitution.

    ``rows[i0, id(mt)] - rows[i0, id(wt)]`` where ``i0 = position1 - 1``.  Reproduces
    ``scripts/make_notebook_13.py:1270-1273``.

    This is a **strictly local** read off the parent's own masked log-softmax row.  It
    cannot see that substituting at one position changes what the model expects at
    another.  In the originating study it was labelled a *secondary* quantity
    everywhere and was explicitly forbidden from being substituted for ΔPLL if it
    happened to correlate better -- picking the better of two quantities after seeing
    both is the thing pre-registration exists to prevent.

    Parameters
    ----------
    parent_rows:
        The ``rows`` array from ``sequence_logprobs(..., keep_rows=True)`` on the
        parent.  **float32** -- see the module docstring.
    position1:
        1-based residue position in the parent.
    """
    i0 = int(position1) - 1
    if not 0 <= i0 < parent_rows.shape[0]:
        raise IndexError(
            f"position1={position1} is outside the parent's {parent_rows.shape[0]} "
            f"scorable positions"
        )
    for res in (wild_type, mutant):
        if res not in residue_ids:
            raise KeyError(
                f"residue {res!r} has no token id; pass it in MaskedLMScorer(residues=...)"
            )
    return float(
        parent_rows[i0, residue_ids[mutant]] - parent_rows[i0, residue_ids[wild_type]]
    )


def score_variants(
    scorer: MaskedLMScorer,
    parent: str,
    variants: Iterable[tuple[str, str]] | Mapping[str, str],
    *,
    tag: str = "",
    parent_name: str | None = None,
    single_position: bool = False,
    batch_size: int | None = None,
) -> list[dict]:
    """Score a parent and a set of variants, returning **measurement only**.

    Parameters
    ----------
    parent:
        The reference sequence.  Its ``pll`` is the subtrahend for every ΔPLL.
    variants:
        ``{name: sequence}`` or an iterable of ``(name, sequence)`` pairs.  If the
        parent itself appears here (by ``parent_name``), it is scored once and its own
        ``delta_pll`` and ``single_pos_marginal`` are exactly ``0.0``.
    tag:
        An opaque label copied into every row -- e.g. which model or seed produced it.
        The harness never interprets it.
    single_position:
        Also emit ``pos1``, ``wt``, ``mt`` and ``single_pos_marginal``.  Requires every
        variant to differ from the parent at exactly one position and to be the same
        length; anything else is an error rather than a guess.

    Returns
    -------
    A list of dicts with keys ``tag, name, n_positions, pll, delta_pll, ppl``, plus
    ``pos1, wt, mt, single_pos_marginal`` when ``single_position`` is true.

    **Nothing else.**  No affinities, no series labels, no CDR regions.  Those are the
    caller's to join on ``name``.  The study's own ``score_ladder`` emitted them
    (``make_notebook_13.py:1275-1281``) because it *was* the study; a library that
    emitted an affinity column would be inviting the reader to believe the harness knew
    something about affinity.  It does not.  The library computes; the study annotates.
    """
    if isinstance(variants, Mapping):
        items = list(variants.items())
    else:
        items = [(n, s) for n, s in variants]

    parent_rows = None
    lp_par, parent_rows = sequence_logprobs(
        scorer,
        parent,
        batch_size=batch_size,
        keep_rows=single_position,
        label=parent_name or "parent",
    )
    pll_par = float(lp_par.mean())

    recs: list[dict] = []
    for name, seq in items:
        is_parent = (parent_name is not None and name == parent_name) or seq == parent
        if is_parent:
            p = pll_par
            n_pos = len(lp_par)
        else:
            lp, _ = sequence_logprobs(scorer, seq, batch_size=batch_size, label=name)
            p = float(lp.mean())
            n_pos = len(lp)

        rec = {
            "tag": tag,
            "name": name,
            "n_positions": int(n_pos),
            "pll": p,
            # By subtraction from the parent's pll, never re-derived.  See delta_pll.
            "delta_pll": 0.0 if is_parent else p - pll_par,
            "ppl": float(np.exp(-p)),
        }

        if single_position:
            if is_parent:
                rec.update(pos1=None, wt=None, mt=None, single_pos_marginal=0.0)
            else:
                if len(seq) != len(parent):
                    raise ValueError(
                        f"{name!r}: length {len(seq)} != parent {len(parent)}; "
                        f"single_position=True requires one substitution in one "
                        f"framework, so lengths must match."
                    )
                diff = [i for i in range(len(seq)) if seq[i] != parent[i]]
                if len(diff) != 1:
                    raise ValueError(
                        f"{name!r}: {len(diff)} substitutions at "
                        f"{[i + 1 for i in diff]}, expected exactly 1 for "
                        f"single_position=True."
                    )
                i = diff[0]
                rec.update(
                    pos1=i + 1,
                    wt=parent[i],
                    mt=seq[i],
                    single_pos_marginal=single_substitution(
                        parent_rows, i + 1, parent[i], seq[i], scorer.residue_ids
                    ),
                )
        recs.append(rec)
    return recs
