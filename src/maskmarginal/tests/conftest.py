"""Fixture resolution, and the policy on what may be vendored.

NOTHING IS VENDORED INTO THIS PACKAGE
-------------------------------------
Tiers 0-3 read the study's own files **in place**, by walking up from this file looking
for the repository that produced them.  If they are not there, those tests skip with an
explicit reason.

That is a licence constraint, not a convenience.
``data/external/vecthorus_us12152317_tfr1_vhh.csv`` carries, in its own
``licence_note`` column:

    "granted US patent text, public record; sequences are claimed subject matter of
    US12152317B2 and their inclusion here grants no licence - research/benchmark use
    only"

Copying those sequences into an installable package would redistribute claimed subject
matter under this package's own licence.  So the tests read them where they already are
or they skip.  Do not add a fixtures directory.

--strict-fixtures
-----------------
Every skip in tiers 0-3 is a *silent* loss of coverage: a green run with all fixtures
missing proves almost nothing.  ``pytest --strict-fixtures`` converts every such skip
into a failure, so CI on a machine that is supposed to have the fixtures cannot pass by
accident.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

# ---------------------------------------------------------------- CLI options


def pytest_addoption(parser):
    parser.addoption(
        "--strict-fixtures",
        action="store_true",
        default=False,
        help=(
            "Turn every missing-fixture / missing-optional-dependency skip into a "
            "failure. Use in CI on a machine that is supposed to have them."
        ),
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "tier0: source-level extraction proof")
    config.addinivalue_line("markers", "tier1: golden statistics")
    config.addinivalue_line("markers", "tier2: golden identity")
    config.addinivalue_line("markers", "tier3: golden scorer (runs forward passes)")
    config.addinivalue_line("markers", "tier4: property tests, no fixtures")


# ------------------------------------------------------------------- skipping


class _StrictSkip(Exception):
    pass


def _skip(request, reason: str):
    """Skip, or fail if ``--strict-fixtures`` was given."""
    if request.config.getoption("--strict-fixtures"):
        pytest.fail(f"--strict-fixtures: would have skipped: {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture
def strict_skip(request):
    """A callable that skips with a reason, or fails under ``--strict-fixtures``."""

    def _f(reason: str):
        _skip(request, reason)

    return _f


# ------------------------------------------------------------------ discovery

#: The study's converged results directory name pattern.
_RESULTS_GLOB = "affinity_ladder_*_CONVERGED"


def _find_repo_root() -> Path | None:
    """Walk up from this file looking for the study repository.

    Identified by containing both ``scripts/make_notebook_13.py`` and a
    ``results/affinity_ladder_*_CONVERGED/`` directory.  An explicit
    ``MASKMARGINAL_FIXTURE_ROOT`` environment variable overrides the search.
    """
    env = os.environ.get("MASKMARGINAL_FIXTURE_ROOT")
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "scripts" / "make_notebook_13.py").is_file() and list(
            (parent / "results").glob(_RESULTS_GLOB)
        ):
            return parent
    return None


@pytest.fixture(scope="session")
def repo_root() -> Path | None:
    return _find_repo_root()


@pytest.fixture
def study_root(repo_root, strict_skip) -> Path:
    if repo_root is None:
        strict_skip(
            "study repository not found: need a parent directory containing both "
            "scripts/make_notebook_13.py and results/affinity_ladder_*_CONVERGED/. "
            "Set MASKMARGINAL_FIXTURE_ROOT to point at it. Fixtures are never "
            "vendored into this package -- see conftest.py for why."
        )
    return repo_root


@pytest.fixture
def golden_dir(study_root, strict_skip) -> Path:
    """The converged results directory.  The newest one if there is more than one."""
    hits = sorted((study_root / "results").glob(_RESULTS_GLOB))
    if not hits:
        strict_skip(f"no results/{_RESULTS_GLOB}/ under {study_root}")
    return hits[-1]


@pytest.fixture
def notebook_source(study_root, strict_skip) -> str:
    """The text of ``scripts/make_notebook_13.py``, the source of truth for tier 0."""
    p = study_root / "scripts" / "make_notebook_13.py"
    if not p.is_file():
        strict_skip(f"{p} not found")
    return p.read_text(encoding="utf-8")


@pytest.fixture
def run_config(golden_dir, strict_skip) -> dict:
    p = golden_dir / "ladder_run_config.json"
    if not p.is_file():
        strict_skip(f"{p} not found")
    return json.loads(p.read_text(encoding="utf-8"))


def _read_golden(golden_dir, name, strict_skip):
    """Read a golden CSV with round-trip float parsing.  See test_tier1's docstring."""
    import pandas as pd

    p = golden_dir / name
    if not p.is_file():
        strict_skip(f"{p} not found")
    return pd.read_csv(p, float_precision="round_trip")


@pytest.fixture
def golden_delta_pll(golden_dir, strict_skip):
    return _read_golden(golden_dir, "ladder_delta_pll.csv", strict_skip)


@pytest.fixture
def golden_per_seed(golden_dir, strict_skip):
    return _read_golden(golden_dir, "ladder_per_seed.csv", strict_skip)


@pytest.fixture
def golden_rho_summary(golden_dir, strict_skip):
    return _read_golden(golden_dir, "ladder_rho_summary.csv", strict_skip)


@pytest.fixture
def golden_leakage(golden_dir, strict_skip):
    return _read_golden(golden_dir, "ladder_leakage_guard.csv", strict_skip)


# ---------------------------------------------------- study sequence fixtures


@pytest.fixture
def ladder_frame(study_root, strict_skip):
    """The 20-sequence affinity ladder (parent A + A1-A19), in the study's order.

    Read in place from ``data/external/``.  Never copied -- see this module's docstring.
    """
    import pandas as pd

    seq_p = study_root / "data" / "external" / "vecthorus_us12152317_tfr1_vhh.csv"
    aff_p = study_root / "data" / "external" / "vecthorus_us12152317_affinity.csv"
    for p in (seq_p, aff_p):
        if not p.is_file():
            strict_skip(f"{p} not found")
    vhh = pd.read_csv(seq_p)
    aff = pd.read_csv(aff_p)
    lad = vhh.merge(aff, on="vhh_name", suffixes=("_seq", "_aff"))
    names = ["A"] + [f"A{i}" for i in range(1, 20)]
    lad = lad[lad.vhh_name.isin(names)].copy()
    lad["order"] = lad.vhh_name.map({n: i for i, n in enumerate(names)})
    lad = lad.sort_values("order").reset_index(drop=True)
    if len(lad) != 20 or list(lad.vhh_name) != names:
        strict_skip(f"ladder has {len(lad)} rows / wrong order; expected 20 in A, A1..A19")
    return lad


@pytest.fixture
def study_pools(study_root, strict_skip):
    """The study's arm-B positives and arm-C length-stratified controls.

    Rebuilt exactly as ``make_notebook_13.py:689-700`` draws them: group the decoys by
    ``cdr3_len``, take as many of each length as the positives have, ``default_rng(0)``.
    """
    import numpy as np
    import pandas as pd

    pos_p = study_root / "kaggle_upload" / "02_tfr1_binders" / "setA_FINAL_tfr1_vh.csv"
    dec_p = study_root / "kaggle_upload" / "03_nanobody_general" / "vh_decoys.csv"
    for p in (pos_p, dec_p):
        if not p.is_file():
            strict_skip(f"{p} not found")
    pos = pd.read_csv(pos_p)
    dec = pd.read_csv(dec_p)
    rng = np.random.default_rng(0)
    ctrl_idx: list = []
    for L, grp in dec.groupby("cdr3_len"):
        want = int((pos.cdr3_len == L).sum())
        take = min(want, len(grp))
        if take:
            ctrl_idx += list(rng.choice(grp.index.values, take, replace=False))
    ctrl = dec.loc[ctrl_idx].reset_index(drop=True)
    if len(ctrl) != len(pos):
        strict_skip(f"arm C pool {len(ctrl)} != arm B pool {len(pos)}")
    return {"positives": pos, "controls": ctrl}


@pytest.fixture
def avida_path(study_root, strict_skip) -> Path:
    p = study_root / "data" / "raw" / "avida" / "AVIDa-hIL6.csv"
    if not p.is_file():
        strict_skip(f"{p} not found (104 MB, not vendored)")
    return p


# ----------------------------------------------- optional dependency fixtures


@pytest.fixture
def require_transformers(strict_skip):
    try:
        import transformers  # noqa: F401
    except ImportError:
        strict_skip(
            "transformers is not installed; install the extra: "
            "pip install maskmarginal[torch]"
        )


@pytest.fixture
def require_torch(strict_skip):
    try:
        import torch  # noqa: F401
    except ImportError:
        strict_skip("torch is not installed; install the extra: maskmarginal[torch]")


@pytest.fixture
def require_biopython(strict_skip):
    try:
        import Bio.Align  # noqa: F401
    except ImportError:
        strict_skip(
            "biopython is not installed; install the extra: "
            "pip install maskmarginal[alignment]"
        )


@pytest.fixture
def require_riot_na(strict_skip):
    try:
        import riot_na  # noqa: F401
    except ImportError:
        strict_skip(
            "riot_na is not installed; install the extra: "
            "pip install maskmarginal[numbering] (NON-COMMERCIAL licence)"
        )


@pytest.fixture
def require_sklearn(strict_skip):
    try:
        import sklearn  # noqa: F401
    except ImportError:
        strict_skip("scikit-learn is not installed (needed for GroupKFold)")
