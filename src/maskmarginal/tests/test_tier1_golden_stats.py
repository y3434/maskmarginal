r"""Tier 1 -- golden statistics from the study's converged run.

READ THIS BEFORE CHANGING ANY read_csv IN THIS FILE
---------------------------------------------------
**Every golden CSV must be parsed with** ``pd.read_csv(..., float_precision="round_trip")``.

pandas' default C parser loses 1 ULP on these files.  Verified, on
``ladder_per_seed.csv`` row 0::

    default            : -0.4035087719298245
    round_trip         : -0.40350877192982454

Across the converged run's CSVs, **803 of 4,257 float cells** differ between the two
parsers.  Those differences then show up as tiny mismatches against freshly computed
values -- and they look *exactly* like a broken extraction: small, numerous, and
concentrated in the statistics columns.  Hours can be lost to that.  The fixtures in
``conftest.py`` all use ``round_trip``; keep it that way.

WHAT IS ASSERTED EXACTLY AND WHAT IS NOT
----------------------------------------
* **Spearman's rho: bit-exactly.**  Rho is a rational function of integer ranks --
  ``1 - 6*sum(d^2)/(n*(n^2-1))`` in the untied case, and a Pearson correlation of rank
  vectors in general.  Every intermediate is an exactly representable small integer or a
  quotient of such.  It reproduces to the last bit on any platform, and this tier
  asserts ``==``.
* **p-values: with a tolerance.**  Rho's p goes through a t or beta survival function.
  Those move between SciPy releases as the implementations are refined.  Asserting a p
  exactly would make the suite fail on a routine SciPy upgrade while telling you nothing
  about the study.  Measured here: recomputing seed 0's ``p_B`` gives
  ``0.09680965248246642`` against the golden ``0.09680965248246652`` -- a 1e-16 relative
  difference from a library version change alone.
* **partial_spearman and paired_bootstrap_delta: tolerance only, both outputs.**
  ``np.linalg.lstsq`` calls LAPACK ``gelsd``, whose result depends on the BLAS build, and
  the bootstrap depends on NumPy's ``Generator`` stream.  Neither is bit-exact across
  platforms, including its rho.
"""

from __future__ import annotations

import numpy as np
import pytest

from maskmarginal import (
    group_rho,
    noise_floor,
    paired_bootstrap_delta,
    partial_spearman,
    partial_spearman_corrected,
    wilcoxon_floor,
)

pytestmark = pytest.mark.tier1

#: Relative tolerance for p-values -- generous, because a p is only ever read to a few
#: significant figures and the point of checking it is to catch a *wrong* test, not a
#: recompiled CDF.
P_RTOL = 1e-6

#: The study's published Wilcoxon floor at n = 10 seeds: 2 / 2**10.
WILCOXON_FLOOR_N10 = 0.001953125


def test_golden_fixtures_are_round_trip_parsed(golden_dir):
    """The thing this module's docstring is about, asserted rather than only described.

    If the default parser agreed with ``round_trip`` on these files, the warning would be
    stale and this test would say so.
    """
    import pandas as pd

    p = golden_dir / "ladder_per_seed.csv"
    default = pd.read_csv(p)
    roundtrip = pd.read_csv(p, float_precision="round_trip")
    n_diff = 0
    for c in default.columns:
        if default[c].dtype.kind == "f":
            a = default[c].to_numpy(dtype=float)
            b = roundtrip[c].to_numpy(dtype=float)
            n_diff += int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
    assert n_diff > 0, (
        "the default C parser now agrees with round_trip on ladder_per_seed.csv; if "
        "that holds for every golden file this module's warning can be relaxed -- but "
        "verify across all of them first"
    )


# --------------------------------------------------------------- rho, exactly


def test_per_seed_rho_reproduces_bit_exactly(golden_delta_pll, golden_per_seed):
    """Every per-seed rho_B and rho_C recomputes to the bit from the ΔPLL table.

    The mouse primary set is the 18 ladder sequences with a measured mouse Kd.  Rho is a
    function of integer ranks, so ``==`` is the right comparison; a tolerance here would
    hide a wrong subset or a wrong column.
    """
    M = golden_delta_pll[golden_delta_pll.kd_mtfr_nm.notna()]
    assert M.groupby("tag").size().unique().tolist() == [18], (
        "the mouse primary subset is not 18 rows per tag"
    )
    for _, row in golden_per_seed.iterrows():
        seed = int(row["seed"])
        for arm, col in (("B", "rho_B"), ("C", "rho_C")):
            rho, p, n = group_rho(
                M,
                f"{arm}|{seed}",
                xcol="delta_pll",
                ycol="log10_kd_m",
                subset_col="vhh_name",
            )
            assert n == int(row["n"]) == 18
            assert rho == row[col], (
                f"seed {seed} arm {arm}: recomputed rho {rho!r} != golden "
                f"{row[col]!r}. Rho is a rational function of integer ranks and must "
                f"reproduce exactly."
            )


def test_per_seed_p_reproduces_within_tolerance(golden_delta_pll, golden_per_seed):
    """The p-values recompute to within tolerance, and only to within tolerance."""
    M = golden_delta_pll[golden_delta_pll.kd_mtfr_nm.notna()]
    for _, row in golden_per_seed.iterrows():
        seed = int(row["seed"])
        for arm, col in (("B", "p_B"), ("C", "p_C")):
            _, p, _ = group_rho(
                M,
                f"{arm}|{seed}",
                xcol="delta_pll",
                ycol="log10_kd_m",
                subset_col="vhh_name",
            )
            assert p == pytest.approx(row[col], rel=P_RTOL), (
                f"seed {seed} arm {arm}: p {p!r} vs golden {row[col]!r}"
            )


def test_rho_summary_pooled_and_series_reproduce_bit_exactly(
    golden_delta_pll, golden_rho_summary
):
    """The published pooled and within-series mouse rho values, recomputed exactly.

    Covers Rule 6's within-series reporting: the alanine and conservative series are
    different mutagenesis strategies and are correlated separately as well as pooled.
    """
    M = golden_delta_pll[golden_delta_pll.kd_mtfr_nm.notna()].copy()
    M["arm"] = M.tag.str.split("|").str[0]
    mouse = golden_rho_summary[golden_rho_summary.target == "mouse_tfr"]

    checked = 0
    for _, row in mouse.iterrows():
        subset = row["subset"]
        arm = row["arm"]
        if subset.startswith("seed_") or subset.startswith("SECONDARY"):
            continue
        g = M[M.arm == arm]
        if subset == "pooled (incl. parent anchor)":
            pass
        elif subset in ("alanine_scan", "conservative"):
            g = g[g.series == subset]
        else:  # pragma: no cover - a new subset label appeared
            continue
        # Arms B and C are means over seeds; arm A is a single model.
        pivot = g.groupby("vhh_name")[["delta_pll", "log10_kd_m"]].mean()
        from scipy.stats import spearmanr

        rho = float(
            spearmanr(pivot.delta_pll.values, pivot.log10_kd_m.values).statistic
        )
        assert len(pivot) == int(row["n"]), (
            f"{arm}/{subset}: n {len(pivot)} != golden {row['n']}"
        )
        assert rho == row["rho"], (
            f"{arm}/{subset}: recomputed rho {rho!r} != golden {row['rho']!r}"
        )
        checked += 1
    assert checked >= 9, f"only checked {checked} rho_summary rows"


def test_secondary_single_pos_marginal_rho_reproduces_bit_exactly(
    golden_delta_pll, golden_rho_summary
):
    """The single-position secondary quantity's published rho, recomputed exactly.

    Labelled SECONDARY in the study and reproduced as such.  It is a strictly local read
    off one masked row and may not be substituted for ΔPLL.
    """
    from scipy.stats import spearmanr

    M = golden_delta_pll[golden_delta_pll.kd_mtfr_nm.notna()].copy()
    M["arm"] = M.tag.str.split("|").str[0]
    rows = golden_rho_summary[
        golden_rho_summary.subset == "SECONDARY_single_pos_marginal"
    ]
    assert len(rows) == 3
    for _, row in rows.iterrows():
        g = M[M.arm == row["arm"]]
        pivot = g.groupby("vhh_name")[["single_pos_marginal", "log10_kd_m"]].mean()
        rho = float(
            spearmanr(pivot.single_pos_marginal.values, pivot.log10_kd_m.values).statistic
        )
        assert len(pivot) == int(row["n"])
        assert rho == row["rho"], f"arm {row['arm']}: {rho!r} != {row['rho']!r}"


# ------------------------------------------------------- floors, noise, tests


def test_wilcoxon_floor_at_ten_seeds(golden_per_seed):
    """The floor is computed from the test itself and equals ``2 / 2**10``."""
    n = len(golden_per_seed)
    assert n == 10, f"expected 10 seeds, golden has {n}"
    floor = wilcoxon_floor(n)
    assert floor == WILCOXON_FLOOR_N10
    assert floor == 2 / 2 ** 10


def test_noise_floor_matches_published_nf_seed(golden_per_seed, run_config):
    """``nf_seed`` is the larger of the two arms' within-arm SD of rho across seeds."""
    nf_b = noise_floor(golden_per_seed.rho_B.values)
    nf_c = noise_floor(golden_per_seed.rho_C.values)
    pub = run_config["nf_seed"]
    assert nf_b == pytest.approx(pub["arm_B"], rel=1e-9), f"{nf_b!r} vs {pub['arm_B']!r}"
    assert nf_c == pytest.approx(pub["arm_C"], rel=1e-9), f"{nf_c!r} vs {pub['arm_C']!r}"
    assert max(nf_b, nf_c) == pytest.approx(pub["floor"], rel=1e-9)


def test_seed_delta_is_rho_b_minus_rho_c(golden_per_seed):
    """The published per-seed delta is exactly ``rho_B - rho_C``."""
    recon = golden_per_seed.rho_B.to_numpy(float) - golden_per_seed.rho_C.to_numpy(float)
    assert np.abs(recon - golden_per_seed.delta.to_numpy(float)).max() == 0.0


def test_wilcoxon_p_is_above_its_own_floor(golden_per_seed):
    """A reported p below its own floor would be an artifact.  This one is not."""
    from scipy.stats import wilcoxon

    d = golden_per_seed.delta.to_numpy(float)
    p = float(wilcoxon(d).pvalue)
    floor = wilcoxon_floor(len(d))
    assert p >= floor, f"p={p!r} is below the n={len(d)} floor {floor!r}"


# ----------------------------------------------------- partial, tolerance only


def _human_frame(golden_delta_pll):
    hp = (
        golden_delta_pll.assign(arm=golden_delta_pll.tag.str.split("|").str[0])
        .groupby(["arm", "vhh_name"])
        .delta_pll.mean()
        .unstack(0)
    )
    meta = golden_delta_pll.drop_duplicates("vhh_name").set_index("vhh_name")[
        ["log10_kd_h", "pos1"]
    ]
    return hp.join(meta, how="inner")


def test_human_raw_rho_reproduces_bit_exactly(golden_delta_pll, golden_rho_summary):
    """The human secondary's raw (un-partialled) rho, at n = 20, exactly."""
    from scipy.stats import spearmanr

    hp = _human_frame(golden_delta_pll)
    assert len(hp) == 20
    rows = golden_rho_summary[
        (golden_rho_summary.target == "human_tfr")
        & (golden_rho_summary.control == "none")
    ]
    assert len(rows) == 3
    for _, row in rows.iterrows():
        rho = float(spearmanr(hp[row["arm"]].values, hp.log10_kd_h.values).statistic)
        assert int(row["n"]) == 20
        assert rho == row["rho"], f"arm {row['arm']}: {rho!r} != {row['rho']!r}"


def test_partial_spearman_reproduces_within_tolerance(
    golden_delta_pll, golden_rho_summary
):
    """The position-controlled human rho at n = 19 -- **tolerance only, both outputs**.

    ``np.linalg.lstsq`` goes through LAPACK ``gelsd``; the result depends on the BLAS
    build, so even the rho is not bit-exact across platforms.  Measured here: library
    ``0.1423562895373804`` vs golden ``0.14235628953738025`` for arm A -- agreement to
    ~1e-15, which is the right order for a least-squares residual.
    """
    hp = _human_frame(golden_delta_pll)
    hp_pos = hp.dropna(subset=["pos1"])
    assert len(hp_pos) == 19, (
        f"position-controlled frame has {len(hp_pos)} rows, expected 19 (the parent "
        f"carries no substitution, so position is undefined for it)"
    )
    rows = golden_rho_summary[
        (golden_rho_summary.target == "human_tfr")
        & (golden_rho_summary.control == "position_partialled")
    ]
    assert len(rows) == 3
    for _, row in rows.iterrows():
        rho, _ = partial_spearman(
            hp_pos[row["arm"]].values, hp_pos.log10_kd_h.values, hp_pos.pos1.values
        )
        assert int(row["n"]) == 19
        assert rho == pytest.approx(row["rho"], rel=1e-12, abs=1e-12), (
            f"arm {row['arm']}: partial rho {rho!r} vs golden {row['rho']!r}"
        )


def test_partial_spearman_p_is_the_studys_anti_conservative_one(golden_delta_pll):
    """The study's published ``p = 0.6720`` at n = 19 must reproduce.

    It is slightly anti-conservative -- ``pearsonr`` uses ``df = n - 2`` where a
    first-order partial needs ``n - 3`` -- and that is reproduced on purpose, because a
    harness that cannot reproduce a published figure is not a harness.

    This test also pins the *direction* of the error: the corrected p must be **larger**.
    """
    hp = _human_frame(golden_delta_pll)
    hp_pos = hp.dropna(subset=["pos1"])
    rho, p = partial_spearman(
        hp_pos["B"].values, hp_pos.log10_kd_h.values, hp_pos.pos1.values
    )
    assert round(p, 4) == 0.6720, (
        f"arm B partial p is {p!r}; the study published 0.6720 at n = 19"
    )
    rho_c, p_corr = partial_spearman_corrected(
        hp_pos["B"].values, hp_pos.log10_kd_h.values, hp_pos.pos1.values
    )
    assert rho_c == rho, "the correction must not move the point estimate"
    assert p_corr > p, (
        f"the df-corrected p ({p_corr!r}) must exceed the anti-conservative one ({p!r})"
    )
    assert round(p_corr, 4) == 0.6815


def test_paired_bootstrap_delta_runs_and_brackets_the_point_estimate(golden_delta_pll):
    """The paired bootstrap over mutants -- **tolerance only**, and a sanity bracket.

    Not bit-exact across NumPy versions (it depends on the ``Generator`` stream), so this
    asserts structure rather than a number: the CI must contain the point estimate, and
    the skip count must be reported.
    """
    from scipy.stats import spearmanr

    M = golden_delta_pll[golden_delta_pll.kd_mtfr_nm.notna()].copy()
    M["arm"] = M.tag.str.split("|").str[0]
    pivot = (
        M.groupby(["arm", "vhh_name"]).delta_pll.mean().unstack(0).join(
            M.drop_duplicates("vhh_name").set_index("vhh_name").log10_kd_m, how="inner"
        )
    ).dropna()
    assert len(pivot) == 18, f"bootstrap frame has {len(pivot)} rows, expected 18"

    xB, xC, y = pivot.B.values, pivot.C.values, pivot.log10_kd_m.values
    point = float(spearmanr(xB, y).statistic) - float(spearmanr(xC, y).statistic)
    res = paired_bootstrap_delta(xB, xC, y, n_boot=2000, seed=7)
    assert res.n_usable + res.n_skipped == res.n_requested
    assert res.ci_low <= point <= res.ci_high, (
        f"the 95% CI [{res.ci_low:.4f}, {res.ci_high:.4f}] does not contain the point "
        f"estimate {point:.4f}"
    )
    assert isinstance(res.excludes_zero, bool)


def test_study_outcome_is_what_the_package_docstring_says(run_config):
    """The framing in ``maskmarginal.__doc__`` matches the run config it describes.

    The package docstring tells users this approach *failed*, with numbers.  If the
    fixture ever disagreed with those numbers, the docstring would be a false claim --
    which for this package is the most important kind of bug.
    """
    import maskmarginal

    rho = run_config["rho"]
    b, c, a = rho["B_mean_over_seeds"], rho["C_mean_over_seeds"], rho["A"]
    assert b < 0 and c < 0
    # arm B (target-adapted) LESS negative than arm C (matched control) == worse
    assert b > c, (
        f"the run config now says arm B ({b}) beat arm C ({c}); the package docstring "
        f"says the opposite"
    )
    doc = maskmarginal.__doc__ or ""
    assert "does not predict binding" in doc
    assert "WORSE than the control" in doc
    for val in (f"{b:.3f}", f"{c:.3f}", f"{a:.3f}"):
        assert val in doc, f"{val} is in the run config but not in the package docstring"
