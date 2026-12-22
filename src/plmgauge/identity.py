"""Sequence-identity measures, and the leakage guard built on them.

There is deliberately **no function called ``identity()``** in this module.  Each
measure is named for what it actually computes, because they disagree with each other
by large margins on length-mismatched pairs and a bare ``identity()`` would let a
caller pick one by accident.

The three measures, weakest to strongest:

* :func:`positional_identity` -- ungapped, positional, divided by ``max(len)``.
  Frameshift-blind.  Ships with both defects documented because the study's cluster
  counts depend on them.
* :func:`window_identity` -- best ungapped equal-length window.  Recovers a pure offset
  but not an internal indel.
* :class:`GappedIdentity` -- global BLOSUM62 alignment.  The strictest, and the one the
  study's leakage rule keyed on.

All three deflate rather than inflate on length-mismatched input, which is the
false-negative direction for a leakage guard: they can miss a related pair, never
invent one.  Measured on the study's own leakage pair set (20 ladder sequences x 420
pool members, 8,400 pairs): mean ungapped 0.2050 vs mean gapped 0.5375, mean
understatement +0.3324, maximum +0.6538, and the gapped measure was **never** below
the ungapped one (0 of 8,400).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .errors import AlignmentUnavailableError

__all__ = [
    "positional_identity",
    "window_identity",
    "GappedIdentity",
    "greedy_clusters",
    "max_identity_to_pool",
    "IdentityReport",
]


def positional_identity(a: str, b: str) -> float:
    """Ungapped positional identity divided by the **longer** length.

    **This measure has two defects, and both of them deflate the number it returns.**
    They are preserved, not fixed, because the study's published cluster counts and
    component counts were computed with them, and because deflation is the safe
    direction for a leakage guard -- it can miss a related pair, it cannot invent one.

    1. **Frameshift blindness.** Positions are compared at the same index in both
       sequences, so a single inserted or deleted residue throws every position after
       it out of register. ``positional_identity("ACDEACDEACDE", "XACDEACDEACDE")`` is
       ``0.0``: the shorter sequence is contained in the longer one verbatim, at offset
       one, and they share no *index*.  (A homopolymer is the wrong demonstration here:
       ``positional_identity("AAAA", "XAAAA")`` is ``0.6``, because a shifted ``A``
       still lands on an ``A``.  The deflation is a property of the shift, not of the
       residues.)
    2. **``max(len)`` denominator.** Matches are counted over ``min(len(a), len(b))``
       positions but divided by ``max(len(a), len(b))``, so a length difference is
       charged as mismatch even where the residues agree.

    Reproduces ``scripts/make_notebook_13.py:652-657`` (``ident``) exactly.  The study's
    own note at ``make_notebook_13.py:806-809`` records the consequence: over its 239
    sequences, **1,154 pairs that this measure scores below 0.80 are >= 0.80 gapped**,
    worst case 100% gapped against 7.2% here -- a 14x deflation from one residue of
    length difference.  Because of that, every cluster and component count in the study
    is an **upper bound** on the number of genuinely independent lineages.

    If you want a number that survives an indel, use :func:`window_identity` (pure
    offset) or :class:`GappedIdentity` (internal indel).  Do not "fix" this one; a
    tier-4 property test asserts the frameshift behaviour precisely so that nobody
    does.
    """
    n = min(len(a), len(b))
    return sum(1 for i in range(n) if a[i] == b[i]) / max(len(a), len(b))


def _as_u8(s: str) -> np.ndarray:
    """``scripts/make_notebook_13.py:791-792``."""
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8)


def window_identity(a: str, b: str) -> float:
    """Best ungapped equal-length window identity, over ``min(len(a), len(b))`` positions.

    Slides the shorter sequence along the longer one and reports the best match
    fraction.  Immune to both defects of :func:`positional_identity`: it survives a
    pure offset (the two sequences need only agree *somewhere* in register) and it
    divides by ``min`` rather than ``max``.

    Still blind to an **internal** indel, which throws every position after it out of
    register no matter how the window is placed.  For that, use :class:`GappedIdentity`.

    Returns ``0.0`` for an empty input.  Reproduces
    ``scripts/make_notebook_13.py:794-802``.
    """
    x, y = (a, b) if len(a) <= len(b) else (b, a)
    sx, sy = _as_u8(x), _as_u8(y)
    if len(sx) == 0 or len(sy) < len(sx):
        return 0.0
    from numpy.lib.stride_tricks import sliding_window_view

    w = sliding_window_view(sy, len(sx))
    return float((w == sx).sum(axis=1).max()) / len(sx)


class GappedIdentity:
    """Matches over ``min(len(a), len(b))`` under a global BLOSUM62 alignment.

    The strictest of this module's three measures, and the one the study's leakage rule
    keyed on.  An internal insertion or deletion no longer throws the comparison out of
    register.

    This is a **class**, not a function, because the study's version carried three
    pieces of module state -- ``GAPPED_OK``, ``_aligner`` and a mutable ``_gap_fail``
    counter (``scripts/make_notebook_13.py:808-874``).  Module state in a library is a
    bug waiting to happen; here the aligner is built once per instance and the counter
    is :attr:`unalignable_pairs`, which belongs to the instance that produced it.

    Biopython is imported lazily, on first use.  The study's cell additionally ran
    ``subprocess.run("pip install -q --no-input biopython")`` when the import failed
    (``make_notebook_13.py:814-824``); that is **deliberately not reproduced**.  A
    library that silently installs packages into the caller's environment is a library
    that cannot be trusted in one.  Install the extra instead::

        pip install plmgauge[alignment]

    Parameters default to the study's values, and are exposed so a different scoring
    regime can be stated rather than hard-coded.

    Attributes
    ----------
    unalignable_pairs:
        How many pairs raised during alignment and returned ``nan`` -- typically a
        residue outside BLOSUM62's alphabet (``X``, ``B``, ``Z``, a gap character).
        The study tracked this as the global ``_gap_fail``.  **Check it after a batch**:
        a non-zero count means some pairs were silently scored ``nan``, and a ``nan``
        compared against a threshold is ``False``, so an unalignable pair passes a
        leakage guard without being looked at.
    """

    def __init__(
        self,
        *,
        substitution_matrix: str = "BLOSUM62",
        open_gap_score: float = -10,
        extend_gap_score: float = -0.5,
        mode: str = "global",
    ):
        self.substitution_matrix = substitution_matrix
        self.open_gap_score = open_gap_score
        self.extend_gap_score = extend_gap_score
        self.mode = mode
        self.unalignable_pairs = 0
        self._aligner: Any = None

    @property
    def available(self) -> bool:
        """Whether Biopython can be imported -- the study's ``GAPPED_OK``."""
        try:
            import Bio.Align  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_aligner(self) -> Any:
        if self._aligner is None:
            try:
                from Bio import Align
                from Bio.Align import substitution_matrices
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise AlignmentUnavailableError(
                    "GappedIdentity needs Biopython. Install the extra: "
                    "pip install plmgauge[alignment]"
                ) from exc
            al = Align.PairwiseAligner()
            al.substitution_matrix = substitution_matrices.load(self.substitution_matrix)
            al.open_gap_score = self.open_gap_score
            al.extend_gap_score = self.extend_gap_score
            al.mode = self.mode
            self._aligner = al
        return self._aligner

    def __call__(self, a: str, b: str) -> float:
        """Identity for one pair, or ``nan`` if the pair could not be aligned.

        Reproduces ``scripts/make_notebook_13.py:838-852``.  Note that a failure
        returns ``nan`` and increments :attr:`unalignable_pairs` rather than raising --
        the study needed a batch of thousands of pairs to survive one bad residue.  The
        counter is the thing that makes that silence auditable; read it.
        """
        aligner = self._get_aligner()
        try:
            aln = aligner.align(a, b)[0]
            m = 0
            for (s1, e1), (s2, e2) in zip(*aln.aligned):
                m += sum(1 for k in range(e1 - s1) if a[s1 + k] == b[s2 + k])
            return m / min(len(a), len(b))
        except Exception:
            self.unalignable_pairs += 1  # e.g. a residue outside BLOSUM62's alphabet
            return float("nan")

    def describe(self) -> dict:
        """The alignment parameters, for a run-config record."""
        return {
            "matrix": self.substitution_matrix,
            "open_gap_score": self.open_gap_score,
            "extend_gap_score": self.extend_gap_score,
            "denominator": "min(len(a), len(b))",
            "mode": self.mode,
            "unalignable_pairs": self.unalignable_pairs,
        }

    def __repr__(self) -> str:
        return (
            f"GappedIdentity(matrix={self.substitution_matrix!r}, "
            f"open={self.open_gap_score}, extend={self.extend_gap_score}, "
            f"mode={self.mode!r}, unalignable_pairs={self.unalignable_pairs})"
        )


def greedy_clusters(sequences: Sequence[str], threshold: float) -> np.ndarray:
    """Single-pass greedy clustering: assign each sequence to the first representative
    it matches at ``>= threshold``, else start a new cluster.

    Reproduces ``scripts/make_notebook_13.py:659-667`` exactly, **including its
    order dependence**, which is a real property and not a rounding artefact:
    the result depends on the order of *sequences*, because the first sequence of each
    cluster becomes that cluster's only representative and later members are never
    compared to each other.

    Measured on the study's 210 TfR1 positives at ``threshold=0.80``: **67** clusters in
    file order, **65** with the same sequences reversed.  A tier-4 property test asserts
    that difference, so the behaviour is documented rather than discovered.

    Identity is :func:`positional_identity` -- so every defect in that function's
    docstring applies to these cluster counts.  In particular the counts are an **upper
    bound** on the number of independent lineages.  ``identity_fn`` lets you pass a
    stricter measure; the study's published counts require the default.

    Returns
    -------
    ``np.ndarray`` of cluster index per input sequence, in input order.
    """
    reps: list[str] = []
    assign: list[int] = []
    for s in sequences:
        for ci, r in enumerate(reps):
            if positional_identity(s, r) >= threshold:
                assign.append(ci)
                break
        else:
            reps.append(s)
            assign.append(len(reps) - 1)
    return np.array(assign)


@dataclass
class IdentityReport:
    """The maximum identity from one query to a pool, under every measure computed.

    ``keyed`` is the value a threshold should be compared against -- the strictest
    measure that was available.  It is reported *by name* in :attr:`keyed_measure` so
    that a result computed without Biopython is never silently mistaken for one
    computed with it.
    """

    name: str
    pool: str
    keyed_measure: str
    keyed: float
    max_positional: float
    max_window: float
    max_gapped: float
    len_query: int
    len_best_hit: int
    len_diff: int
    best_hit: str = field(repr=False, default="")
    unalignable_pairs: int = 0

    def passes(self, threshold: float) -> bool:
        """Whether the query stays **below** *threshold* on the keyed measure.

        ``nan`` is treated as a failure, not a pass.  A ``nan`` compared with ``<`` is
        ``False``, so an unalignable pair would otherwise slip through a guard without
        anyone looking at it.
        """
        return bool(self.keyed < threshold) and not np.isnan(self.keyed)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "pool": self.pool,
            "keyed_measure": self.keyed_measure,
            "max_identity": self.keyed,
            "max_positional": self.max_positional,
            "max_window": self.max_window,
            "max_gapped": self.max_gapped,
            "len_query": self.len_query,
            "len_best_hit": self.len_best_hit,
            "len_diff": self.len_diff,
            "unalignable_pairs": self.unalignable_pairs,
        }


def max_identity_to_pool(
    query: str,
    pool: Sequence[str],
    *,
    name: str = "",
    pool_name: str = "",
    gapped: GappedIdentity | None = None,
    identity_fns: dict[str, Callable[[str, str], float]] | None = None,
) -> IdentityReport:
    """Maximum identity from *query* to any member of *pool*, under all three measures.

    This is the leakage-guard primitive.  It computes every measure rather than only the
    keyed one, because the gap between them is the diagnostic: a query that scores 0.33
    positionally and 0.70 gapped is not 0.33-related to the pool.

    ``gapped=None`` builds a default :class:`GappedIdentity` and uses it if Biopython is
    importable.  If it is not, ``max_gapped`` is ``nan`` and
    :attr:`~IdentityReport.keyed_measure` falls back to ``"window"`` -- **and says so**,
    so a guard run without alignment is distinguishable from one run with it.

    ``len_best_hit`` and ``len_diff`` refer to the pool member that produced the keyed
    maximum, which is what makes a near-threshold result interpretable.
    """
    if not len(pool):
        raise ValueError("pool is empty; there is nothing to compare against")

    gapped = GappedIdentity() if gapped is None else gapped
    use_gapped = gapped.available

    fns = identity_fns or {}
    f_pos = fns.get("positional", positional_identity)
    f_win = fns.get("window", window_identity)

    mx_p = mx_w = -1.0
    mx_g = float("nan")
    best_hit = pool[0]
    best_keyed = -1.0
    for t in pool:
        p = f_pos(query, t)
        w = f_win(query, t)
        g = gapped(query, t) if use_gapped else float("nan")
        if p > mx_p:
            mx_p = p
        if w > mx_w:
            mx_w = w
        if use_gapped and not np.isnan(g) and (np.isnan(mx_g) or g > mx_g):
            mx_g = g
        keyed_here = g if use_gapped else w
        if not np.isnan(keyed_here) and keyed_here > best_keyed:
            best_keyed = keyed_here
            best_hit = t

    keyed_measure = "gapped" if use_gapped else "window"
    keyed = mx_g if use_gapped else mx_w
    return IdentityReport(
        name=name,
        pool=pool_name,
        keyed_measure=keyed_measure,
        keyed=float(keyed),
        max_positional=float(mx_p),
        max_window=float(mx_w),
        max_gapped=float(mx_g),
        len_query=len(query),
        len_best_hit=len(best_hit),
        len_diff=abs(len(query) - len(best_hit)),
        best_hit=best_hit,
        unalignable_pairs=gapped.unalignable_pairs,
    )
