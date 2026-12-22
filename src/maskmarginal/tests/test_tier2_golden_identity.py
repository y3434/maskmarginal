"""Tier 2 -- golden identity, clustering and the cluster-disjoint split.

``ladder_leakage_guard.csv`` holds 40 rows (20 ladder sequences x 2 pools) and three
``max_*_any`` columns per row: **120 values**, all of which this tier recomputes and
asserts **bit-exactly**.

Identity values are exact rationals -- a count of matching positions over an integer
denominator -- so they reproduce to the bit on any platform, including the gapped
measure, whose alignment is an integer-scored dynamic program.  Verified: all 120
reproduce at maximum absolute difference exactly ``0.0``.  A tolerance here would hide a
changed denominator, which is precisely the class of bug this tier exists to catch.

The cluster counts (67 positives, 209 controls at 0.80) and the 180/30 fold-0 split are
asserted as published integers.
"""

from __future__ import annotations

import numpy as np
import pytest

from maskmarginal import (
    GappedIdentity,
    greedy_clusters,
    max_identity_to_pool,
    positional_identity,
    window_identity,
)

pytestmark = pytest.mark.tier2

#: Published cluster counts at 80% identity (``make_notebook_13.py:669-676``).
N_CLUSTERS_POSITIVES = 67
N_CLUSTERS_CONTROLS = 209
CLUSTER_THRESH = 0.80

#: The study's cluster-grouped inner validation split: GroupKFold(7), fold 0.
FOLD0_TRAIN, FOLD0_VAL = 180, 30


def test_cluster_counts_match_published(study_pools):
    """67 positive clusters and 209 control clusters at 0.80, exactly as published.

    The asymmetry is real and was carried forward from the study's notebook 02: the
    control pool barely clusters at all.  It handicaps the target-adapted arm, which is
    why the study treated ``B > C`` as the conservative direction.
    """
    pos = study_pools["positives"]
    ctrl = study_pools["controls"]
    assert len(pos) == len(ctrl) == 210

    cp = greedy_clusters(pos.sequence.tolist(), CLUSTER_THRESH)
    cc = greedy_clusters(ctrl.sequence.tolist(), CLUSTER_THRESH)
    assert len(set(cp.tolist())) == N_CLUSTERS_POSITIVES, (
        f"positives gave {len(set(cp.tolist()))} clusters, published "
        f"{N_CLUSTERS_POSITIVES}"
    )
    assert len(set(cc.tolist())) == N_CLUSTERS_CONTROLS, (
        f"controls gave {len(set(cc.tolist()))} clusters, published "
        f"{N_CLUSTERS_CONTROLS}"
    )


def test_fold0_split_is_180_30_and_cluster_disjoint(study_pools, require_sklearn):
    """The published inner validation split: 180 train / 30 val, no cluster in both."""
    from sklearn.model_selection import GroupKFold

    pos = study_pools["positives"].copy()
    pos["cluster"] = greedy_clusters(pos.sequence.tolist(), CLUSTER_THRESH)
    tr, va = list(GroupKFold(n_splits=7).split(pos.sequence, groups=pos.cluster))[0]
    assert (len(tr), len(va)) == (FOLD0_TRAIN, FOLD0_VAL), (
        f"fold 0 split is {len(tr)}/{len(va)}, published {FOLD0_TRAIN}/{FOLD0_VAL}"
    )
    overlap = set(pos.cluster.iloc[tr]) & set(pos.cluster.iloc[va])
    assert not overlap, f"clusters {sorted(overlap)} appear in both train and val"


def test_leakage_guard_120_values_bit_exact(
    golden_leakage, ladder_frame, study_pools, require_biopython
):
    """All 40 rows x 3 measures recompute bit-exactly against the published guard.

    This is the single strongest end-to-end check on the identity module: it exercises
    all three measures, the max-over-pool reduction, and the exact pool construction,
    against numbers the study published.
    """
    import pandas as pd

    gapped = GappedIdentity()
    pools = {
        "B_tfr1_positives": study_pools["positives"].sequence.tolist(),
        "C_nanobody_general": study_pools["controls"].sequence.tolist(),
    }

    rows = []
    for _, r in ladder_frame.iterrows():
        for pool_name, pool in pools.items():
            rep = max_identity_to_pool(
                r.sequence,
                pool,
                name=r.vhh_name,
                pool_name=pool_name,
                gapped=gapped,
            )
            rows.append(rep.as_dict())
    got = pd.DataFrame(rows).rename(columns={"name": "vhh_name"})

    merged = golden_leakage.merge(got, on=["vhh_name", "pool"], suffixes=("_want", "_got"))
    assert len(merged) == 40, f"merged {len(merged)} rows, expected 40"

    pairs = [
        ("max_plain_any", "max_positional"),
        ("max_window_any", "max_window"),
        ("max_gapped_any", "max_gapped"),
    ]
    n_checked = 0
    for want_col, got_col in pairs:
        w = merged[want_col].to_numpy(dtype=np.float64)
        g = merged[got_col].to_numpy(dtype=np.float64)
        bad = np.flatnonzero(w != g)
        assert bad.size == 0, (
            f"{want_col}: {bad.size}/40 values differ from the published guard. "
            f"First: row {merged.vhh_name.iloc[bad[0]]}/{merged.pool.iloc[bad[0]]} "
            f"want {w[bad[0]]!r} got {g[bad[0]]!r}. Identity is an exact rational and "
            f"must reproduce bitwise."
        )
        n_checked += len(w)
    assert n_checked == 120, f"checked {n_checked} values, expected 120"
    assert gapped.unalignable_pairs == 0, (
        f"{gapped.unalignable_pairs} pairs could not be aligned and were scored nan; "
        f"the study recorded 0"
    )


def test_keyed_measure_is_gapped_when_biopython_present(
    golden_leakage, ladder_frame, study_pools, require_biopython
):
    """The guard keys on the gapped measure, and says so, as the study recorded."""
    assert set(golden_leakage.keyed_measure) == {"gapped_ident"}
    rep = max_identity_to_pool(
        ladder_frame.sequence.iloc[0],
        study_pools["positives"].sequence.tolist()[:20],
        name="A",
        pool_name="B_tfr1_positives",
    )
    assert rep.keyed_measure == "gapped"
    assert rep.keyed == rep.max_gapped


def test_published_max_identity_stays_below_the_leak_threshold(
    golden_leakage, run_config
):
    """Rule 5: nothing in the ladder reaches 95% identity to any training pool."""
    thresh = run_config["cfg"]["leak_thresh"]
    assert thresh == 0.95
    assert golden_leakage.max_identity.max() < thresh
    published = run_config["rule5_max_identity"]
    assert golden_leakage.max_identity.max() == pytest.approx(
        published["keyed"], rel=1e-12
    )


def test_gapped_exceeds_ungapped_on_the_study_pairs(
    ladder_frame, study_pools, require_biopython
):
    """The deflation documented in :mod:`maskmarginal.identity`, re-measured.

    Over a sample of the study's own leakage pairs the gapped measure is **never** below
    the positional one.  That one-sidedness is what makes the ungapped measures safe for
    a leakage guard: they can miss a related pair, they cannot invent one.
    """
    gapped = GappedIdentity()
    pool = study_pools["controls"].sequence.tolist()[:30]
    deltas = []
    for s in ladder_frame.sequence.tolist()[:5]:
        for t in pool:
            p = positional_identity(s, t)
            g = gapped(s, t)
            assert not np.isnan(g)
            deltas.append(g - p)
            assert g >= p - 1e-12, (
                f"gapped ({g}) below positional ({p}); the deflation is supposed to be "
                f"one-directional"
            )
    deltas = np.asarray(deltas)
    assert deltas.mean() > 0.2, (
        f"mean understatement is only {deltas.mean():.4f}; the module docstring claims "
        f"~0.33 on the full pair set"
    )


def test_window_sits_between_positional_and_gapped(
    ladder_frame, study_pools, require_biopython
):
    """The three measures are ordered weakest to strongest, as documented."""
    gapped = GappedIdentity()
    pool = study_pools["positives"].sequence.tolist()[:25]
    for s in ladder_frame.sequence.tolist()[:4]:
        for t in pool:
            p, w, g = positional_identity(s, t), window_identity(s, t), gapped(s, t)
            assert p <= w + 1e-12, f"positional {p} > window {w}"
            assert w <= g + 1e-12, f"window {w} > gapped {g}"
