"""Statistics the study computed over the measurement, reproduced faithfully.

Two conventions run through this module.

**Rho reproduces to the bit; p does not.**  Spearman's rho is a rational function of
integer ranks, so it reproduces exactly across platforms and library versions.  Its
p-value goes through a t or beta CDF and moves between SciPy releases.  Anything here
that returns both returns a rho you may compare exactly and a p you must compare with a
tolerance.  :func:`partial_spearman` and :func:`paired_bootstrap_delta` are not bit-exact
in *either* output across platforms, because they go through LAPACK ``gelsd`` and a
resampling loop respectively.

**A p below its own floor is an artifact.**  A rank test on ``n`` paired observations
cannot return a two-sided p below a value fixed by ``n`` alone.  :func:`wilcoxon_floor`
computes it so it can be printed next to the p rather than assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = [
    "group_rho",
    "wilcoxon_floor",
    "permutation_p",
    "partial_spearman",
    "partial_spearman_corrected",
    "noise_floor",
    "paired_bootstrap_delta",
    "BootstrapResult",
]


def group_rho(
    frame: Any,
    tag: str,
    *,
    xcol: str,
    ycol: str,
    tag_col: str = "tag",
    subset: Sequence[str] | None = None,
    subset_col: str = "name",
    min_n: int = 4,
    min_unique_x: int = 3,
) -> tuple[float, float, int]:
    """Spearman rho between two columns of one tag's rows.

    Reproduces ``scripts/make_notebook_13.py:1606-1613`` (``rho_of``), with the study's
    hard-coded column names (``vhh_name``, ``log10_kd_m``, ``delta_pll``) made into
    parameters.

    Returns ``(rho, p, n)``, and ``(nan, nan, n)`` when the group is too small or too
    degenerate to correlate -- fewer than ``min_n`` rows, or fewer than
    ``min_unique_x`` distinct ``xcol`` values.  Returning ``nan`` rather than raising is
    the study's behaviour and is right here: a per-subgroup sweep must be able to report
    "too few points" for one subgroup without losing the others.

    ``rho`` reproduces bit-exactly -- verified against the study's per-seed golden CSV.
    ``p`` does not; compare it with a tolerance.
    """
    from scipy.stats import spearmanr

    g = frame[frame[tag_col] == tag]
    if subset is not None:
        g = g[g[subset_col].isin(subset)]
    if len(g) < min_n or g[xcol].nunique() < min_unique_x:
        return float("nan"), float("nan"), len(g)
    r = spearmanr(g[xcol].values, g[ycol].values)
    return float(r.statistic), float(r.pvalue), len(g)


def wilcoxon_floor(n: int) -> float:
    """The smallest two-sided p the signed-rank test can return at this ``n``.

    **Computed, not quoted.**  Reproduces ``scripts/make_notebook_13.py:1646-1652``: it
    runs ``wilcoxon`` on an all-same-sign vector ``[1..n]``, which is the most extreme
    configuration the test can see, and returns that p.

    At ``n = 10`` this is ``2 / 2**10 = 0.001953125`` -- verified.  A reported p below
    its own floor is impossible, so quoting one means quoting an artifact; print this
    beside the p so the comparison is visible.

    Returns ``nan`` for an ``n`` the test refuses (``n < 1``).
    """
    from scipy.stats import wilcoxon

    try:
        return float(wilcoxon(np.arange(1.0, n + 1)).pvalue)
    except ValueError:
        return float("nan")


def permutation_p(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int,
    seed: int = 11,
) -> tuple[float, float]:
    """Two-sided permutation p for a single Spearman rho.

    Reproduces ``scripts/make_notebook_13.py:1849-1863`` (``perm_p``) exactly, including
    the ``(hits + 1) / (n_perm + 1)`` estimator, the ``-1e-12`` comparison slack, and the
    ``default_rng(seed)`` stream.

    The add-one estimator means the returned p can never be ``0`` -- its own floor is
    ``1 / (n_perm + 1)``.  At the study's ``n_perm = 20000`` that is ``4.9998e-05``.

    Reproducible for a given ``seed`` and ``n_perm``, but **not** across NumPy versions
    that change ``Generator.shuffle``; it is a resampling result, so compare with a
    tolerance.

    Returns ``(rho, p)``, or ``(nan, nan)`` when rho is not finite.
    """
    from scipy.stats import spearmanr

    r0 = spearmanr(x, y).statistic
    if not np.isfinite(r0):
        return float("nan"), float("nan")
    g = np.random.default_rng(seed)
    yv = np.asarray(y, dtype=float).copy()
    hits = 0
    for _ in range(n_perm):
        g.shuffle(yv)
        r = spearmanr(x, yv).statistic
        if np.isfinite(r) and abs(r) >= abs(r0) - 1e-12:
            hits += 1
    return float(r0), (hits + 1) / (n_perm + 1)


def partial_spearman(
    x: Sequence[float],
    y: Sequence[float],
    z: Sequence[float],
) -> tuple[float, float]:
    """First-order partial Spearman correlation of ``x`` and ``y`` given ``z``.

    Ranks all three, residualises ``rank(x)`` and ``rank(y)`` on ``rank(z)`` by least
    squares, then Pearson-correlates the residuals.  Reproduces
    ``scripts/make_notebook_13.py:1976-1984`` exactly.

    .. warning::

       **The returned p is slightly anti-conservative.**  It comes straight from
       ``scipy.stats.pearsonr`` on the residuals, which uses ``df = n - 2``.  A
       first-order partial correlation has spent one further degree of freedom on the
       covariate, so the correct reference distribution has ``df = n - 3``.  The p is
       therefore a little smaller than it should be.

       This is reproduced faithfully and on purpose: the study's published
       ``p = 0.6720`` at ``n = 19`` is this number, and the harness must be able to
       reproduce a published figure.  Verified: this function returns
       ``0.6719915645054595`` on the study's arm-B human frame.

       For a p with the right degrees of freedom use
       :func:`partial_spearman_corrected`.  At the study's own n the difference is
       immaterial to the conclusion (0.6720 vs 0.6815, both far from significant), but
       it grows as ``n`` shrinks and as ``|rho|`` grows -- exactly the regime where a
       borderline claim would be made.

    Neither output is bit-exact across platforms: ``np.linalg.lstsq`` calls LAPACK
    ``gelsd``, whose result depends on the BLAS build.  Compare with a tolerance.

    Returns ``(rho_partial, p)``.
    """
    from scipy.stats import pearsonr, rankdata

    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.column_stack([np.ones_like(rz, dtype=float), rz.astype(float)])
    ex = rx - Z @ np.linalg.lstsq(Z, rx.astype(float), rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry.astype(float), rcond=None)[0]
    r = pearsonr(ex, ey)
    return float(r.statistic), float(r.pvalue)


def partial_spearman_corrected(
    x: Sequence[float],
    y: Sequence[float],
    z: Sequence[float],
) -> tuple[float, float]:
    """:func:`partial_spearman` with the degrees of freedom a first-order partial needs.

    Same rho -- the point estimate is unaffected -- but the p is computed against
    ``df = n - 3`` instead of ``n - 2``, via ``t = rho * sqrt(df / (1 - rho**2))``.

    Use this for new work.  Use :func:`partial_spearman` only to reproduce the study's
    published figures.

    Returns ``(rho_partial, p_corrected)``.  ``p`` is ``nan`` when ``n <= 3`` (no degrees
    of freedom left) or when ``|rho| == 1``.
    """
    from scipy.stats import t as tdist

    rho, _ = partial_spearman(x, y, z)
    n = len(np.asarray(x))
    df = n - 3
    if df <= 0 or not np.isfinite(rho) or abs(rho) >= 1.0:
        return float(rho), float("nan")
    tval = rho * math.sqrt(df / (1.0 - rho * rho))
    return float(rho), float(2 * tdist.sf(abs(tval), df))


def noise_floor(values: Sequence[float], ddof: int = 1) -> float:
    """Within-arm standard deviation of a statistic across repeats.

    The study's ``nf_seed`` (``scripts/make_notebook_13.py:1677-1682``): the sample SD
    of rho across seeds, computed per arm, with the **larger** of the two arms taken as
    the floor.  An observed difference smaller than this is not distinguishable from
    re-seeding the same procedure.

    This function computes one arm's SD; take ``max()`` over arms yourself, so that the
    choice is visible in the calling code rather than buried here.

    ``ddof=1`` (sample SD) is the study's choice and the right one: the seeds are a
    sample from the seed distribution, not the whole of it.
    """
    return float(np.std(np.asarray(values, dtype=float), ddof=ddof))


@dataclass
class BootstrapResult:
    """The outcome of a paired bootstrap over observations.

    ``excludes_zero`` is the thing a reader looks at, so it is computed here once rather
    than re-derived at each call site.
    """

    mean: float
    ci_low: float
    ci_high: float
    n_usable: int
    n_skipped: int
    n_requested: int
    replicates: np.ndarray | None = None

    @property
    def excludes_zero(self) -> bool:
        return bool(self.ci_low > 0 or self.ci_high < 0)

    def as_dict(self) -> dict:
        return {
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "excludes_zero": self.excludes_zero,
            "n_usable": self.n_usable,
            "n_skipped": self.n_skipped,
            "n_requested": self.n_requested,
        }


def paired_bootstrap_delta(
    x1: Sequence[float],
    x2: Sequence[float],
    y: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 7,
    percentiles: tuple[float, float] = (2.5, 97.5),
    min_unique: int = 3,
    keep_replicates: bool = False,
) -> BootstrapResult:
    """Bootstrap the difference ``rho(x1, y) - rho(x2, y)`` over observations.

    Reproduces ``scripts/make_notebook_13.py:1784-1800``.  Resamples **observation
    indices**, so ``x1``, ``x2`` and ``y`` are resampled together -- the comparison is
    paired by construction, which is the whole point: both arms see the same drawn
    observations in every replicate.

    Draws where the resample is too degenerate to rank (fewer than ``min_unique``
    distinct ``y`` or ``x1`` values) are **skipped, not counted**, exactly as the study
    did.  :attr:`BootstrapResult.n_skipped` records how many, because a large skip count
    means the CI is over a different population than the caller asked for.

    This answers a different question from a seed-level test: *would a different set of
    observations have given a different ordering?* rather than *would a different random
    seed?*  The two are separate uncertainty estimates over different populations.  If
    they disagree, that is information about which resampling the result depends on --
    not a reason to quote whichever interval is narrower.

    Not bit-exact across NumPy versions; compare with a tolerance.
    """
    from scipy.stats import spearmanr

    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y = np.asarray(y, dtype=float)
    if not (len(x1) == len(x2) == len(y)):
        raise ValueError(
            f"paired bootstrap needs equal lengths, got {len(x1)}, {len(x2)}, {len(y)}"
        )

    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    n_skip = 0
    for _ in range(n_boot):
        ii = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ii])) < min_unique or len(np.unique(x1[ii])) < min_unique:
            n_skip += 1
            continue
        r1 = spearmanr(x1[ii], y[ii]).statistic
        r2 = spearmanr(x2[ii], y[ii]).statistic
        if np.isfinite(r1) and np.isfinite(r2):
            deltas.append(r1 - r2)
    arr = np.asarray(deltas, dtype=float)
    if arr.size == 0:
        return BootstrapResult(
            float("nan"), float("nan"), float("nan"), 0, n_skip, n_boot, None
        )
    lo, hi = np.percentile(arr, list(percentiles))
    return BootstrapResult(
        mean=float(arr.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        n_usable=int(arr.size),
        n_skipped=int(n_skip),
        n_requested=int(n_boot),
        replicates=arr if keep_replicates else None,
    )
