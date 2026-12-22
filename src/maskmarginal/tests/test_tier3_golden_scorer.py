"""Tier 3 -- golden scorer.  Real forward passes against the study's published numbers.

Why arm A is the only trustworthy fixture
-----------------------------------------
``tag == "A|base"`` is the **unadapted base model**: no LoRA, no training, no seeds.  It
is reproducible from the HuggingFace checkpoint alone.  Every other tag in
``ladder_delta_pll.csv`` is a LoRA-adapted model whose weights depended on a training
run that is not reproducible from the repository.

That the arm-A block is trustworthy was verified directly: the 20 ``A|base`` rows are
**byte-identical** between ``results/affinity_ladder_2026-12-20/`` and
``results/affinity_ladder_2026-12-21_CONVERGED/``::

    $ grep '^A|base,' .../2026-12-20/ladder_delta_pll.csv       | sha256sum
    3c9a609482915ccebdf070afd2bd009bfab54f3a66a738f619f606d324553aba
    $ grep '^A|base,' .../2026-12-21_CONVERGED/ladder_delta_pll.csv | sha256sum
    3c9a609482915ccebdf070afd2bd009bfab54f3a66a738f619f606d324553aba

Two independent runs, a day apart, produced the same bytes.  That is what makes it a
fixture rather than a recording.

What is asserted, and why
-------------------------
1. **Rank order, exactly.**  ``spearmanr(got, want).statistic == 1.0``.  Rank order is
   what the study's statistic actually consumes, and it survives float drift completely.
   This is the assertion that would catch a genuinely broken extraction.
2. **Values, to a measured tolerance.**  The study ran on CUDA with torch 2.11 and
   transformers 4.57; this test may run anywhere.  float32 matmuls do not reassociate
   identically across devices, so the values drift in the last few ULPs.  The tolerances
   below were **measured on a real run and then pinned** -- never guessed, and never
   loosened to make a failure go away.
3. **Bit-exactness, opt-in.**  Set ``MASKMARGINAL_BITEXACT=1`` to additionally demand
   bitwise equality.  Skipped otherwise, and it never gates CI: demanding it would make
   the suite fail on every machine that is not the study's Kaggle GPU, which is the
   opposite of a useful signal.

MEASURED DRIFT (CPU, torch 2.14.0+cpu, transformers 5.27.1, against the CUDA golden):

    column                 max_abs_diff    max_rel_diff   bit-exact
    pll                    9.148e-08       1.071e-07      0/20
    delta_pll              1.120e-07       1.746e-04      1/20
    ppl                    2.183e-07       9.148e-08      0/20
    single_pos_marginal    2.384e-06       1.147e-04      3/20

The ``single_pos_marginal`` drift is ~20x the ``pll`` drift because it is a difference of
two **float32** log-softmax entries (see :mod:`maskmarginal.scoring` on dtypes), where
``pll`` is a mean of float64 values.  Its relative drift looks large only because the
differences themselves are small.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.tier3

#: Pinned environment, transcribed from ``ladder_run_config.json``.
MODEL_ID = "NaturalAntibody/nanoBERT"
SPACED_TOKENIZER = False
MAX_LEN = 160
N_BASE_PARAMS = 14_466_777
HIDDEN = 320
N_LAYERS = 6

#: Tolerances MEASURED on a CPU run against the CUDA golden, then pinned with ~4x
#: headroom.  Do not loosen these to make a failure pass -- a failure here means the
#: extraction is not faithful, which is a reason to stop, not to widen a bound.
TOL = {
    "pll": 5e-07,
    "delta_pll": 5e-07,
    "ppl": 1e-06,
    "single_pos_marginal": 1e-05,
}

#: What was actually measured, kept beside the pins so the headroom is visible.
MEASURED_MAX_ABS = {
    "pll": 9.148252e-08,
    "delta_pll": 1.120303e-07,
    "ppl": 2.183478e-07,
    "single_pos_marginal": 2.384186e-06,
}


@pytest.fixture(scope="module")
def _arm_a_cache():
    return {}


@pytest.fixture
def arm_a(
    require_transformers,
    require_torch,
    golden_delta_pll,
    ladder_frame,
    run_config,
    _arm_a_cache,
    strict_skip,
):
    """Score the 20 ladder sequences with the unadapted base model, once per session.

    Returns ``(got_frame, want_frame)`` aligned on ``name``.
    """
    import pandas as pd

    from maskmarginal import MaskedLMScorer, score_variants

    # The run config must still describe the environment this test pins.
    assert run_config["model_id"] == MODEL_ID, (
        f"run config says model_id={run_config['model_id']!r}, this test pins "
        f"{MODEL_ID!r}"
    )
    assert bool(run_config["spaced_tokenizer"]) is SPACED_TOKENIZER
    assert int(run_config["cfg"]["max_len"]) == MAX_LEN
    assert int(run_config["n_base_params"]) == N_BASE_PARAMS

    want = golden_delta_pll[golden_delta_pll.tag == "A|base"].reset_index(drop=True)
    if len(want) != 20:
        strict_skip(f"golden A|base block has {len(want)} rows, expected 20")

    if "got" not in _arm_a_cache:
        try:
            scorer = MaskedLMScorer.from_pretrained(
                MODEL_ID, max_len=MAX_LEN, device="cpu"
            )
        except Exception as exc:  # offline, rate-limited, checkpoint moved
            strict_skip(
                f"could not load {MODEL_ID} ({type(exc).__name__}: {str(exc)[:120]}). "
                f"This tier needs network access or a warm HF cache."
            )
        # The checkpoint must be the one the study used, not merely one by that name.
        n_params = sum(p.numel() for p in scorer.model.parameters())
        assert n_params == N_BASE_PARAMS, (
            f"{MODEL_ID} now has {n_params:,} parameters; the study recorded "
            f"{N_BASE_PARAMS:,}. This is not the same checkpoint and the golden values "
            f"do not apply."
        )
        assert scorer.model.config.hidden_size == HIDDEN
        assert scorer.model.config.num_hidden_layers == N_LAYERS
        assert scorer.spaced is SPACED_TOKENIZER, (
            f"tokenizer format probe returned spaced={scorer.spaced}, the study "
            f"recorded {SPACED_TOKENIZER}"
        )

        parent = ladder_frame.loc[ladder_frame.vhh_name == "A", "sequence"].iloc[0]
        variants = list(zip(ladder_frame.vhh_name, ladder_frame.sequence))
        _arm_a_cache["got"] = pd.DataFrame(
            score_variants(
                scorer,
                parent,
                variants,
                tag="A|base",
                parent_name="A",
                single_position=True,
            )
        )

    got = _arm_a_cache["got"]
    merged = want.merge(
        got, left_on="vhh_name", right_on="name", suffixes=("_want", "_got")
    )
    assert len(merged) == 20, f"merged {len(merged)} rows, expected 20"
    return merged


# ------------------------------------------------------------------ the tests


@pytest.mark.parametrize("col", ["pll", "delta_pll"])
def test_rank_order_is_exact(arm_a, col):
    """``spearmanr(got, want).statistic == 1.0`` -- exactly, not approximately.

    This is the load-bearing assertion of this tier.  The study's primary statistic is a
    rank correlation, so rank order is what it consumes; if the extraction were wrong in
    any way that mattered, the ordering of 20 values would not survive.  Float drift
    cannot break it.
    """
    from scipy.stats import spearmanr

    w = arm_a[col + "_want"].to_numpy(dtype=np.float64)
    g = arm_a[col + "_got"].to_numpy(dtype=np.float64)
    stat = spearmanr(g, w).statistic
    assert stat == 1.0, (
        f"{col}: rank order does not match the golden values exactly "
        f"(spearman rho = {stat!r}). This is not float drift -- the extraction is "
        f"wrong. Do NOT loosen a tolerance; find the bug."
    )


@pytest.mark.parametrize("col", sorted(TOL))
def test_values_within_measured_tolerance(arm_a, col):
    """Values match to a tolerance that was measured first and pinned second."""
    w = arm_a[col + "_want"].to_numpy(dtype=np.float64)
    g = arm_a[col + "_got"].to_numpy(dtype=np.float64)
    ad = np.abs(w - g)
    worst = int(np.argmax(ad))
    assert ad.max() <= TOL[col], (
        f"{col}: max abs diff {ad.max():.6e} exceeds the pinned tolerance "
        f"{TOL[col]:.1e} (measured {MEASURED_MAX_ABS[col]:.3e} when pinned). "
        f"Worst row: {arm_a.vhh_name.iloc[worst]} "
        f"want={w[worst]!r} got={g[worst]!r}. "
        f"If this fails, the extraction changed -- do not widen the bound."
    )


def test_parent_delta_and_marginal_are_exactly_zero(arm_a):
    """The parent compared against itself is exactly ``0.0``, not merely close to it."""
    row = arm_a[arm_a.vhh_name == "A"].iloc[0]
    assert row["delta_pll_got"] == 0.0, f"parent delta_pll is {row['delta_pll_got']!r}"
    assert row["single_pos_marginal_got"] == 0.0
    # and the golden file agrees
    assert row["delta_pll_want"] == 0.0
    assert row["single_pos_marginal_want"] == 0.0


def test_delta_pll_reconstructs_from_pll_by_subtraction(arm_a):
    """ΔPLL is the parent-subtracted PLL, bitwise, in the golden file itself.

    Verified against all 420 golden rows at maximum absolute difference exactly ``0.0``;
    this checks the 20 arm-A rows as a standing regression on that property.  It is what
    licenses :func:`maskmarginal.scoring.delta_pll` to subtract rather than re-derive.
    """
    pw = arm_a.set_index("vhh_name")["pll_want"]
    dw = arm_a.set_index("vhh_name")["delta_pll_want"]
    recon = pw - pw["A"]
    diff = np.abs(recon.to_numpy() - dw.to_numpy()).max()
    assert diff == 0.0, (
        f"golden delta_pll does not reconstruct from golden pll by subtraction "
        f"(max abs diff {diff!r}); it must have been re-derived"
    )


def test_single_pos_marginal_is_float32_exact_in_golden(arm_a):
    """The golden ``single_pos_marginal`` values are float32-exact; ``pll`` is not.

    This is the fingerprint of the two load-bearing dtypes in
    :func:`maskmarginal.scoring.sequence_logprobs` -- ``rows`` float32, ``out`` float64.
    If somebody widened ``rows`` to float64, the published marginals would stop being
    float32-representable and this test would catch it.
    """
    spm = arm_a["single_pos_marginal_want"].to_numpy(dtype=np.float64)
    assert np.all(spm.astype(np.float32).astype(np.float64) == spm), (
        "golden single_pos_marginal is not float32-exact; the dtype assumption in "
        "sequence_logprobs is wrong"
    )
    pll_w = arm_a["pll_want"].to_numpy(dtype=np.float64)
    assert not np.all(pll_w.astype(np.float32).astype(np.float64) == pll_w), (
        "golden pll IS float32-exact, which it should not be -- `out` is float64"
    )


def test_ppl_is_exp_minus_pll(arm_a):
    """``ppl == exp(-pll)`` in our own output, bitwise."""
    g_pll = arm_a["pll_got"].to_numpy(dtype=np.float64)
    g_ppl = arm_a["ppl_got"].to_numpy(dtype=np.float64)
    assert (np.exp(-g_pll) == g_ppl).all()


def test_n_positions_matches_sequence_length(arm_a, ladder_frame):
    """Every ladder sequence scored at full length -- i.e. nothing was truncated."""
    lengths = dict(zip(ladder_frame.vhh_name, ladder_frame.sequence.str.len()))
    for _, r in arm_a.iterrows():
        assert r["n_positions"] == lengths[r["vhh_name"]], (
            f"{r['vhh_name']}: scored {r['n_positions']} positions for a "
            f"{lengths[r['vhh_name']]}-residue sequence"
        )


@pytest.mark.skipif(
    os.environ.get("MASKMARGINAL_BITEXACT", "") not in ("1", "true", "True"),
    reason=(
        "bit-exactness is opt-in: set MASKMARGINAL_BITEXACT=1. It only holds on the "
        "study's own CUDA environment (torch 2.11.0+cu130, transformers 4.57.6) and "
        "must never gate CI."
    ),
)
@pytest.mark.parametrize("col", sorted(TOL))
def test_bit_exact_opt_in(arm_a, col):
    w = arm_a[col + "_want"].to_numpy(dtype=np.float64)
    g = arm_a[col + "_got"].to_numpy(dtype=np.float64)
    n_exact = int((w == g).sum())
    assert n_exact == len(w), (
        f"{col}: only {n_exact}/{len(w)} values are bit-exact. Expected on the study's "
        f"environment only."
    )
