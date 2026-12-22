"""BERT-style corruption and batching -- **reproduction support only**.

This module is deliberately **not re-exported** from :mod:`maskmarginal`.  It exists so
that the study's training-time masking can be reproduced and verified, not because
anybody should reach for it to train something.  The library's subject is the
*measurement*: masked-marginal PLL and its statistics.  Training is out of scope, and
the study's ``train_arm`` is deliberately not shipped at all.

Import it explicitly if you need it::

    from maskmarginal.masking import mask_batch, iter_batches

The only coverage these two functions can have is the tier-0 source-level extraction
proof, which runs the notebook's own version against this one in the same process and
asserts bitwise equality.  There is no golden fixture for them: the study recorded
trained *results*, never the corruption masks that produced them.
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

__all__ = ["mask_batch", "iter_batches"]


def mask_batch(ids: Any, prob: Any, gen: Any, spec: Any) -> tuple[Any, Any]:
    """Standard BERT 80/10/10 corruption, restricted to residue positions.

    Reproduces ``scripts/make_notebook_13.py:1086-1104`` (``mask_batch``), with ``tok``
    and ``SPECIAL`` taken from *spec* instead of module globals.

    Parameters
    ----------
    ids:
        ``LongTensor`` of token ids, any shape.
    prob:
        Masking probability.  A float, **or** a tensor broadcastable to ``ids.shape`` --
        the comparison is ``torch.rand(ids.shape) < prob``, so a per-position schedule
        works unchanged.  A tier-4 property test asserts that.
    gen:
        ``torch.Generator``.  Every random draw goes through it, so the corruption is
        reproducible for a seeded generator.
    spec:
        A :class:`~maskmarginal.model.TokenizerSpec`, for ``special_ids``,
        ``mask_token_id`` and the vocabulary size.

    Returns
    -------
    ``(corrupted_ids, labels)``.  ``labels`` is ``-100`` everywhere except the selected
    positions, which is what a HuggingFace MLM head ignores.

    Guarantees, all asserted in the tier-4 property tests:

    * A special token is **never** selected as a target.
    * At least one target is always selected, even when the sampled mask is empty --
      the study's fallback picks the first candidate position.
    * The 80/10/10 split is over one shared ``r`` draw: 80% become ``[MASK]``, 10% a
      random token, 10% are left unchanged but still scored.

    Note that the random-replacement branch draws from ``randint(len(tokenizer))``, i.e.
    the whole vocabulary **including special tokens**.  That is BERT's own behaviour and
    the study's; it is preserved.  It means a corrupted position may receive a special
    id -- which is distinct from the guarantee above, that a special id is never
    *selected* as a target.
    """
    import torch

    tok = spec.tokenizer
    labels = ids.clone()
    cand = torch.ones_like(ids, dtype=torch.bool)
    for sp in spec.special_ids:
        cand &= ids != sp
    sel = (torch.rand(ids.shape, generator=gen) < prob) & cand
    if not sel.any():  # guarantee >=1 target
        p = cand.nonzero()
        if len(p):
            sel[tuple(p[0])] = True
    labels[~sel] = -100
    r = torch.rand(ids.shape, generator=gen)
    ids = ids.clone()
    ids[sel & (r < 0.8)] = spec.mask_token_id
    rnd = torch.randint(len(tok), ids.shape, generator=gen)
    swap = sel & (r >= 0.8) & (r < 0.9)
    ids[swap] = rnd[swap]
    return ids, labels


def iter_batches(
    sequences: Sequence[str],
    batch_size: int,
    gen: Any,
    spec: Any,
) -> Iterator[Any]:
    """Shuffle *sequences* and yield tokenized, padded batches.

    Reproduces ``scripts/make_notebook_13.py:1106-1112`` (``make_batches``).  Renamed
    from ``make_batches`` because it is a generator and the name should say so.

    The permutation comes from *gen*, so a seeded generator gives a reproducible epoch
    order.  Truncation is at ``spec.max_len``; unlike the scoring path, this one does
    **not** raise on truncation, because that is what the study's training loop did --
    which is a reason not to use this module for anything you care about.
    """
    import torch

    order = torch.randperm(len(sequences), generator=gen).tolist()
    for i in range(0, len(order), batch_size):
        chunk = [sequences[j] for j in order[i : i + batch_size]]
        yield spec.encode_batch(chunk)
