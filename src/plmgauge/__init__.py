"""plmgauge -- the masked-marginal DeltaPLL measurement harness from a
pre-registered study.

WHAT THIS IS
------------
This package computes a quantity and its statistics.

The quantity is the **masked-marginal pseudo-log-likelihood** (PLL) of a sequence under
a masked language model: mask each residue in turn, read ``log p(true residue | rest)``
off the log-softmax, and take the mean.  ``DeltaPLL`` is the difference between a
variant's PLL and its parent's.  Around that sit the statistics the study computed over
it -- rank correlations, permutation and signed-rank tests, noise floors, a paired
bootstrap -- plus the sequence-identity measures its leakage guard used and the CDR-H3
extractor its data pipeline used.

WHAT THIS IS NOT
----------------
**It does not predict binding.**  Nothing in this package knows anything about an
antigen, an epitope, or an affinity.  ``DeltaPLL`` is a statement about how typical a
sequence looks to a language model, and nothing more.

This matters because the obvious hope -- that adapting a protein language model to a
target's known binders makes its pseudo-likelihood track affinity -- is the hypothesis
the originating study pre-registered and tested.  **It failed.**  In that study the
target-adapted arm ranked measured affinities *worse* than its matched control:

    Spearman rho against log10 Kd (mouse TfR, n = 18), 10 seeds; rho is expected to be
    NEGATIVE if the hypothesis holds, and MORE negative is better:

        arm B, target-adapted  : rho = -0.388  (mean over 10 seeds)
        arm C, matched control : rho = -0.456  (mean over 10 seeds)
        arm A, unadapted base  : rho = -0.327  (one deterministic model)

    The adapted arm was WORSE than the control it was matched against on 9 of the 10
    seeds (seed 9 went the other way, by 0.0144).  The seed-level signed-rank p is
    0.0039 against a computed floor of 0.0020, and the mean gap of 0.0677 clears the
    seed noise floor of 0.0553 -- but the observation-level paired bootstrap CI,
    [-0.053, +0.258], includes zero.  The two resamplings disagree, and the harness
    reports both rather than quoting whichever is narrower.

    The confirmatory run of the same protocol returned NO DETECTABLE DIFFERENCE, and
    the re-run above is labelled EXPLORATORY in its own run config precisely because
    its motivation was post hoc.

    Note what arm C was: a model adapted on general nanobodies, matched to arm B for
    size and CDR3-length distribution but carrying no information about the target.  It
    ranked the measured affinities better.  Whatever DeltaPLL is tracking here, it is not
    target affinity.

So: if you came here hoping to rank candidate binders, this package will not do that,
and the study it comes from is evidence that the approach does not do that.  What it
will do is compute DeltaPLL reproducibly, state its uncertainty honestly, and refuse to
score a sequence it had to truncate.

Use it to measure.  Use it to reproduce.  Do not use it to choose what to synthesise.

No function in this package is named so as to imply otherwise.  There is no
``predict``, no ``rank``, no ``score_binders``; :func:`score_variants` emits
measurement columns only (``tag, name, n_positions, pll, delta_pll, ppl``) and leaves
affinities, series labels and region annotations to the caller, to be joined on
``name``.  The library computes; the study annotates.

DESIGN NOTES THAT WILL BITE YOU IF YOU IGNORE THEM
--------------------------------------------------
* **``max_len`` is required and has no default.**  Truncation is this harness's one
  failure mode that yields a plausible wrong number instead of an error.  A default
  would silently truncate somebody else's protein.  A sequence that does not survive
  tokenisation raises :class:`~plmgauge.errors.TruncatedSequenceError` -- a real
  exception, not an ``assert``, because ``assert`` vanishes under ``python -O``.
* **Two dtypes are load-bearing.**  In :func:`sequence_logprobs`, ``out`` is float64 and
  ``rows`` is float32.  Do not widen ``rows``; the study's published single-position
  marginals are float32-exact and would change.
* **``delta_pll`` is computed by subtraction** from the parent's already-computed
  ``pll``, never re-derived.  A parent against itself is exactly ``0.0``.
* **There is no bare ``identity()``.**  The three identity measures disagree by large
  margins on length-mismatched pairs; each is named for what it computes.
  :func:`positional_identity` ships with both of its defects documented and a property
  test pinning the frameshift behaviour, so nobody "fixes" it.
* **:func:`partial_spearman` is slightly anti-conservative** -- it takes its p from
  ``pearsonr`` at ``df = n - 2`` where a first-order partial needs ``n - 3``.  That is
  faithful to the study and required to reproduce its published figures.  Use
  :func:`partial_spearman_corrected` for new work.
* **Rho reproduces to the bit; p does not.**  Spearman's rho is a rational function of
  integer ranks.  Its p goes through a t/beta CDF that moves between SciPy releases.

SUBMODULES
----------
* :mod:`plmgauge.model` -- tokenizer contract and the scoring context.
* :mod:`plmgauge.scoring` -- PLL, pseudo-perplexity, DeltaPLL, variant scoring.
* :mod:`plmgauge.identity` -- the three identity measures, clustering, leakage guard.
* :mod:`plmgauge.stats` -- the study's statistics, reproduced faithfully.
* :mod:`plmgauge.cdr3` -- layered CDR-H3 extraction with an attrition census.
* :mod:`plmgauge.masking` -- BERT corruption and batching.  **Not re-exported**; it
  is reproduction support, and training is out of scope.  The study's ``train_arm`` is
  deliberately not shipped: a library that fine-tunes a protein LM and ranks your
  candidates is the framing this package exists to refuse.
* :mod:`plmgauge.errors` -- the exceptions, each replacing a bare ``assert``.

OPTIONAL EXTRAS
---------------
``pip install plmgauge[torch]``      -- transformers; needed for any forward pass.
``pip install plmgauge[alignment]``  -- biopython; needed for ``GappedIdentity``.
``pip install plmgauge[numbering]``  -- riot_na; needed for exact CDR-H3 numbering.
                                            **riot_na is NON-COMMERCIAL licensed**,
                                            which is why it is not a dependency.

All three are imported lazily, so ``import plmgauge`` works without any of them.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .cdr3 import CDR3Result, attrition_census, extract_cdr3, extract_cdr3_batch
from .errors import (
    AlignmentUnavailableError,
    CDR3ExtractionError,
    PLMGaugeError,
    NumberingUnavailableError,
    TokenizerContractError,
    TruncatedSequenceError,
    UnknownResidueError,
)
from .identity import (
    GappedIdentity,
    IdentityReport,
    greedy_clusters,
    max_identity_to_pool,
    positional_identity,
    window_identity,
)
from .model import (
    MaskedLMScorer,
    TokenizerSpec,
    describe_tokenizer,
    probe_spaced,
    residue_token_ids,
)
from .scoring import (
    delta_pll,
    mean_pseudo_perplexity,
    pll,
    pseudo_perplexity,
    score_variants,
    sequence_logprobs,
    single_substitution,
)
from .stats import (
    BootstrapResult,
    group_rho,
    noise_floor,
    paired_bootstrap_delta,
    partial_spearman,
    partial_spearman_corrected,
    permutation_p,
    wilcoxon_floor,
)

__all__ = [
    "__version__",
    # model
    "MaskedLMScorer",
    "TokenizerSpec",
    "probe_spaced",
    "describe_tokenizer",
    "residue_token_ids",
    # scoring
    "sequence_logprobs",
    "pll",
    "pseudo_perplexity",
    "mean_pseudo_perplexity",
    "delta_pll",
    "score_variants",
    "single_substitution",
    # identity
    "positional_identity",
    "window_identity",
    "GappedIdentity",
    "greedy_clusters",
    "max_identity_to_pool",
    "IdentityReport",
    # stats
    "group_rho",
    "wilcoxon_floor",
    "permutation_p",
    "partial_spearman",
    "partial_spearman_corrected",
    "noise_floor",
    "paired_bootstrap_delta",
    "BootstrapResult",
    # cdr3
    "extract_cdr3",
    "extract_cdr3_batch",
    "CDR3Result",
    "attrition_census",
    # errors
    "PLMGaugeError",
    "TruncatedSequenceError",
    "TokenizerContractError",
    "UnknownResidueError",
    "AlignmentUnavailableError",
    "NumberingUnavailableError",
    "CDR3ExtractionError",
]
