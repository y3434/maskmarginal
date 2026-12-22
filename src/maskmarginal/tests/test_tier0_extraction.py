"""Tier 0 -- source-level extraction proof.

This tier does not trust that the library reproduces the study's functions.  It lifts
each function's **source text** straight out of ``scripts/make_notebook_13.py``, where it
lives as a Python string literal inside notebook-generator code, ``exec``s it with the
notebook's own globals, and runs the notebook's version against the library's version
**in the same process**, asserting **bitwise** equality.

Why bitwise, and why in one process
-----------------------------------
Comparing in the same process removes every confound except the code itself: same NumPy,
same SciPy, same libm, same rounding mode.  Under those conditions two implementations of
the same arithmetic must agree to the last bit.  ``allclose`` would hide exactly the
class of bug this tier exists to catch -- a reordered accumulation, a changed dtype, a
``min``/``max`` swap in a denominator.  So floats are compared with ``==`` and arrays
with ``.tobytes()``.

Un-escaping
-----------
Inside those string literals the only escape is ``\\"`` (which forms the ``\\"\\"\\"``
docstring fences).  Un-escaping is therefore exactly ``text.replace('\\\\"', '"')`` and
nothing else.

SHA-256 pinning
---------------
Each lifted block's SHA-256 is pinned.  A pin failing does not mean the library is
broken -- it means the source of truth moved, and somebody must decide whether the
library should follow.  The whole file's digest is pinned too.

For ``mask_batch`` and ``iter_batches`` this is the **only** coverage that exists.  The
study recorded trained results, never the corruption masks that produced them, so there
is no golden fixture for them and never can be.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from maskmarginal import (
    greedy_clusters,
    permutation_p,
    positional_identity,
    wilcoxon_floor,
    window_identity,
)
from maskmarginal.identity import _as_u8
from maskmarginal.stats import partial_spearman

pytestmark = pytest.mark.tier0

#: SHA-256 of ``scripts/make_notebook_13.py`` as this tier was written against it.
NOTEBOOK_SHA256 = "29f7ae11ac0beee4b51660994c5d901a7adf1b833f94632c72a0e9b87a77fe99"

#: SHA-256 of each lifted block after un-escaping, and the line it starts on.  Both
#: measured, not guessed.  ``seq_logprobs`` is recorded at the line of its
#: ``@torch.no_grad()`` decorator, which the lift includes -- the brief's "1115" counts
#: from the ``def``.
BLOCK_PINS = {
    "ident": ("8782b016098bbabe3912d5cc62cb2094ceb20e1cd7919e1f48cb929745493dae", 652),
    "greedy_clusters": ("6bc76ed55b805a8bfe0573fd09d813b1526c75dbde1984c8bdc55dc6dced0dfc", 659),
    "_as_u8": ("4cdee2e2930c0fb199cbb4fe7b15a9dda706b906ac05eef26f818d42a4203c42", 791),
    "window_identity": ("3c12515ea381ec8ab2e863cb1d60cc748859bd641f06e4e5985cb6a1f355f90a", 794),
    "gapped_identity": ("42aaeb919b2cdc828634d1d57feb7ba37a86f5eac56fb864027c340644db67c4", 838),
    "encode": ("66cbe85e09852146e6a8bebdcd8a6a8b7527bcb5271b5012d6fddabfb59284d6", 1008),
    "mask_batch": ("da59809ea6ea3fad11bc9efddbefad5b8fd4fc8d1e8e445f7bbe570cc03fa430", 1086),
    "make_batches": ("2bb979d3c8da26c33ddd0b4213c12ca86e696750e4248defe4f8e77823a82e71", 1106),
    "seq_logprobs": ("d613206377be4ec2190dd6393246e5d7373f7bf8d97a6a743863591edd003d6e", 1114),
    "pll": ("e4a61300b5600ce87354490c65baa70f59b4dd89ad7ffd49b75263c64ef12b6a", 1147),
    "mean_ppl": ("bbfd8f974f84ccdcc0e7d35cc08d29d502bec492c27ad9e08a8264ff062412f2", 1159),
    "rho_of": ("ddc1e6e5b3e29ef3d3012276858ff3bb3faf6b2639a783b3206529e814af06fb", 1606),
    "wilcoxon_floor": ("4d80129d6290355c76617bbc4c0c8268571a53847752d4faaeddabf5195b2d9b", 1646),
    "perm_p": ("6eb4719620da36a452567f71c6d5a2d0153508e0ec030444eacf0df0682c5810", 1849),
    "partial_spearman": ("97064968f94e6b3ad77682953b211aad8e678fc9969729672b084eb4c58510e0", 1976),
}


def unescape(text: str) -> str:
    """The complete un-escaping for a lifted block.  Exactly one substitution."""
    return text.replace('\\"', '"')


def lift_match(source: str, name: str) -> re.Match:
    """Locate one function's source in the notebook generator.

    The pattern anchors on ``def <name>(`` at the start of a line (column 0 inside the
    string literal) and runs to the next line that starts with a non-whitespace
    character, which is the end of the function body.  An optional ``@torch.no_grad()``
    decorator line immediately above is included.

    Asserts the pattern matched **exactly once**, so a rename or a duplicate definition
    is an error rather than a silent pick of the wrong one.
    """
    pat = re.compile(
        r"^(?:@torch\.no_grad\(\)\n)?def %s\(.*?(?=^\S|\Z)" % re.escape(name),
        re.M | re.S,
    )
    hits = pat.findall(source)
    assert len(hits) == 1, (
        f"expected exactly one definition of {name!r} in make_notebook_13.py, "
        f"found {len(hits)}"
    )
    m = pat.search(source)
    assert m is not None
    return m


def lift(source: str, name: str) -> str:
    """The un-escaped source text of one function."""
    return unescape(lift_match(source, name).group(0))


def lift_line(source: str, name: str) -> int:
    """The 1-based line the lifted block starts on."""
    return source[: lift_match(source, name).start()].count("\n") + 1


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -------------------------------------------------------------- source pinning


def test_notebook_source_sha256(study_root):
    """The source of truth is the file this tier was written against."""
    p = study_root / "scripts" / "make_notebook_13.py"
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == NOTEBOOK_SHA256, (
        f"make_notebook_13.py has changed.\n  expected {NOTEBOOK_SHA256}\n  got      "
        f"{got}\nThis does not mean the library is wrong -- it means the source of "
        f"truth moved. Re-verify every lifted block before updating this pin."
    )


@pytest.mark.parametrize("name", sorted(BLOCK_PINS))
def test_block_lifts_and_compiles(notebook_source, name):
    """Every block lifts uniquely, un-escapes to valid Python, and matches its pin."""
    src = lift(notebook_source, name)
    compile(src, f"<lifted {name}>", "exec")
    assert '\\"' not in src, f"{name}: un-escaping left a backslash-quote behind"
    want_sha, want_line = BLOCK_PINS[name]
    assert _sha(src) == want_sha, (
        f"{name}: lifted source digest {_sha(src)} does not match pin {want_sha}. The "
        f"source of truth moved; re-verify before updating."
    )
    got_line = lift_line(notebook_source, name)
    assert got_line == want_line, (
        f"{name}: starts at line {got_line}, pinned at {want_line}"
    )


# ------------------------------------------------------ the equality proofs


@pytest.fixture
def nb(notebook_source):
    """A namespace with the notebook's versions exec'd into it.

    Globals the lifted bodies close over are supplied here, which is itself a check: if
    a body referenced a global this fixture does not provide, it would fail loudly.
    """
    import numpy as _np

    ns: dict = {"np": _np, "float": float, "min": min, "max": max, "sum": sum}
    try:
        import torch as _torch

        ns["torch"] = _torch
    except ImportError:
        pass
    from numpy.lib.stride_tricks import sliding_window_view

    ns["sliding_window_view"] = sliding_window_view
    from scipy.stats import spearmanr, wilcoxon

    ns["spearmanr"] = spearmanr
    ns["wilcoxon"] = wilcoxon

    for name in ("ident", "greedy_clusters", "_as_u8", "window_identity",
                 "rho_of", "wilcoxon_floor", "perm_p", "partial_spearman"):
        exec(lift(notebook_source, name), ns)
    return ns


# A 22-residue SYNTHETIC FR1 and its single-substitution variant, for the near-identical
# 22-mer case in the identity comparisons below.  Both are prefixes of the synthetic VHH
# scaffold in ``test_tier4_properties.py`` (``SYNTHETIC_VHH``): the ``_R`` form is that
# scaffold's own FR1, and the ``_K`` form differs from it only at the conserved FR1
# position-19 K/R polymorphism.  They agree at 21 of 22 positions, which is the only
# property these cases rely on -- every test here feeds the *same* input to the library
# and to the lifted notebook cell and compares the two, so the sequence is an input,
# never the thing under test.
#
# They are synthetic for a licensing reason.  These two cases originally used the first
# 22 residues of VHH A (SEQ ID NO: 4) and of VHH B (SEQ ID NO: 8) of US 12,152,317 B2 --
# deliberately not reproduced here, because quoting a claimed fragment in a comment
# inlines it just as surely as assigning it to a name.  Such a prefix looks like generic
# germline framework and is not: measured, those two fragments occur in 20 and in 7 of
# the 29 rows of ``data/external/vecthorus_us12152317_tfr1_vhh.csv``, and in 0 of the
# 573,891 rows of ``data/raw/avida/AVIDa-hIL6.csv``.  A1-A19 are single-substitution
# variants of A, so such a prefix tracks the patent family and nothing else.
# ``maskmarginal`` ships under MIT, which would purport to grant rights over any claimed
# sequence inlined in it; see the ``licence_note`` column of that CSV.  The two
# replacements below occur in 0 of its 29 rows.
#
# DO NOT "fix" these by pasting a real or published sequence back in.
SYNTHETIC_FR1_K = "QVQLQESGGGLVQAGGSLKLSC"
SYNTHETIC_FR1_R = "QVQLQESGGGLVQAGGSLRLSC"

SEQ_PAIRS = [
    ("QVQLVESGGG", "QVQLVESGGG"),
    ("QVQLVESGGG", "QVQLVESGGA"),
    ("AAAA", "XAAAA"),
    ("AAAA", "AAAAX"),
    ("ACDEFGHIKL", "ACDEFGHIK"),
    (SYNTHETIC_FR1_K, SYNTHETIC_FR1_R),
    ("MKYLLPTAAAGLLLLAAQPAMA", "QVQLQESGGGLVQAGGSLRLSC"),
    ("A", "A"),
    ("A", "AAAAAAAAAA"),
]


@pytest.mark.parametrize("a,b", SEQ_PAIRS)
def test_positional_identity_bitwise(nb, a, b):
    """``positional_identity`` == the notebook's ``ident``, bit for bit."""
    want = nb["ident"](a, b)
    got = positional_identity(a, b)
    assert got == want, f"ident({a!r},{b!r}): notebook {want!r} != library {got!r}"


@pytest.mark.parametrize("a,b", SEQ_PAIRS)
def test_window_identity_bitwise(nb, a, b):
    want = nb["window_identity"](a, b)
    got = window_identity(a, b)
    assert got == want, f"window_identity({a!r},{b!r}): {want!r} != {got!r}"


@pytest.mark.parametrize("s", ["QVQLVESGGG", "A", "ACDEFGHIKLMNPQRSTVWY"])
def test_as_u8_bitwise(nb, s):
    want = nb["_as_u8"](s)
    got = _as_u8(s)
    assert got.tobytes() == want.tobytes()
    assert got.dtype == want.dtype


def test_greedy_clusters_bitwise(nb):
    """Cluster assignments match as raw bytes, not merely as equal arrays."""
    rng = np.random.default_rng(3)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    seqs = ["".join(rng.choice(list(alphabet), 30)) for _ in range(40)]
    # plus some near-duplicates so clusters actually form
    seqs += [s[:28] + "AA" for s in seqs[:10]]
    for thresh in (0.5, 0.8, 0.95):
        want = nb["greedy_clusters"](seqs, thresh)
        got = greedy_clusters(seqs, thresh)
        assert got.tobytes() == want.tobytes(), f"threshold {thresh}"
        assert got.dtype == want.dtype


def test_wilcoxon_floor_bitwise(nb):
    for n in (5, 6, 8, 10, 12, 20):
        want = nb["wilcoxon_floor"](n)
        got = wilcoxon_floor(n)
        assert got == want, f"n={n}: notebook {want!r} != library {got!r}"


def test_permutation_p_bitwise(nb):
    """Same rho and same p, including the (hits+1)/(n+1) estimator and the rng stream."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=18)
    y = rng.normal(size=18)
    for n_perm, seed in ((200, 11), (500, 3)):
        want = nb["perm_p"](x, y, n_perm, seed)
        got = permutation_p(x, y, n_perm, seed)
        assert got[0] == want[0], f"rho: {want[0]!r} != {got[0]!r}"
        assert got[1] == want[1], f"p: {want[1]!r} != {got[1]!r}"


def test_partial_spearman_bitwise(nb):
    """Same process, same LAPACK call -- so this one is bitwise here even though it is
    not bitwise *across* platforms (``gelsd`` depends on the BLAS build)."""
    rng = np.random.default_rng(5)
    for n in (19, 25, 40):
        x, y, z = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        want = nb["partial_spearman"](x, y, z)
        got = partial_spearman(x, y, z)
        assert got[0] == want[0], f"n={n} rho: {want[0]!r} != {got[0]!r}"
        assert got[1] == want[1], f"n={n} p: {want[1]!r} != {got[1]!r}"


def test_group_rho_bitwise(nb, strict_skip):
    """``group_rho`` == the notebook's ``rho_of``, on a frame shaped like the study's."""
    import pandas as pd

    from maskmarginal import group_rho

    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "tag": ["A|base"] * 18 + ["B|0"] * 18 + ["tiny"] * 2,
            "vhh_name": [f"v{i}" for i in range(18)] * 2 + ["v0", "v1"],
            "delta_pll": list(rng.normal(size=36)) + [0.0, 0.0],
            "log10_kd_m": list(rng.normal(size=36)) + [1.0, 2.0],
        }
    )
    for tag in ("A|base", "B|0", "tiny", "absent"):
        want = nb["rho_of"](tag, frame, ycol="log10_kd_m", xcol="delta_pll")
        got = group_rho(
            frame, tag, xcol="delta_pll", ycol="log10_kd_m", subset_col="vhh_name"
        )
        assert got[2] == want[2], f"{tag}: n {want[2]} != {got[2]}"
        for i, label in ((0, "rho"), (1, "p")):
            if np.isnan(want[i]):
                assert np.isnan(got[i]), f"{tag} {label}: expected nan, got {got[i]!r}"
            else:
                assert got[i] == want[i], f"{tag} {label}: {want[i]!r} != {got[i]!r}"


def test_gapped_identity_bitwise(notebook_source, require_biopython):
    """``GappedIdentity`` == the notebook's ``gapped_identity``.

    The notebook's body closes over ``GAPPED_OK``, ``_aligner`` and ``_gap_fail``, which
    are built here the way its own cell built them
    (``make_notebook_13.py:808-836``) -- including ``mode``, which the study left at
    ``PairwiseAligner``'s default and recorded as ``"global"`` in its run config.
    """
    from Bio import Align
    from Bio.Align import substitution_matrices

    from maskmarginal import GappedIdentity

    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    assert al.mode == "global", f"PairwiseAligner default mode is now {al.mode!r}"

    ns = {"GAPPED_OK": True, "_aligner": al, "_gap_fail": 0, "float": float,
          "min": min, "sum": sum, "zip": zip, "range": range}
    exec(lift(notebook_source, "gapped_identity"), ns)

    gi = GappedIdentity()
    pairs = [
        (SYNTHETIC_FR1_K, SYNTHETIC_FR1_R),
        ("QVQLQESGGGLVQAGGSLRLSC", "QVQLQESGGGLVQAGGSLRLS"),
        ("ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVW"),
        ("AAAAAAAAAA", "AAAAAAAAAAA"),
    ]
    for a, b in pairs:
        want = ns["gapped_identity"](a, b)
        got = gi(a, b)
        assert got == want, f"gapped({a!r},{b!r}): notebook {want!r} != library {got!r}"


# ------------------------------------------- mask_batch / iter_batches coverage


def test_mask_batch_bitwise(notebook_source, require_torch):
    """The **only** coverage ``mask_batch`` can have.

    No golden fixture exists: the study recorded trained results, never the corruption
    masks that produced them.  So the notebook's version and the library's are driven
    from identical seeded generators and compared as raw bytes.
    """
    import torch

    from maskmarginal.masking import mask_batch

    class _Tok:
        """A minimal stand-in: ``mask_batch`` touches only these three things."""

        mask_token_id = 4
        all_special_ids = [0, 1, 2, 3, 4]

        def __len__(self):
            return 32

    class _Spec:
        tokenizer = _Tok()
        special_ids = frozenset(_Tok.all_special_ids)
        mask_token_id = 4

    tok = _Tok()
    ns = {"torch": torch, "tok": tok, "SPECIAL": set(tok.all_special_ids),
          "len": len, "tuple": tuple}
    exec(lift(notebook_source, "mask_batch"), ns)

    for prob in (0.15, 0.0, 1.0):
        for seed in (0, 1, 7):
            ids = torch.randint(5, 32, (4, 16), generator=torch.Generator().manual_seed(99))
            ids[:, 0] = 1
            ids[:, -1] = 2
            g1 = torch.Generator().manual_seed(seed)
            g2 = torch.Generator().manual_seed(seed)
            w_ids, w_lab = ns["mask_batch"](ids, prob, g1)
            g_ids, g_lab = mask_batch(ids, prob, g2, _Spec())
            assert g_ids.numpy().tobytes() == w_ids.numpy().tobytes(), (
                f"prob={prob} seed={seed}: corrupted ids differ"
            )
            assert g_lab.numpy().tobytes() == w_lab.numpy().tobytes(), (
                f"prob={prob} seed={seed}: labels differ"
            )


def test_iter_batches_bitwise(notebook_source, require_torch):
    """``iter_batches`` yields the notebook's ``make_batches`` batches, byte for byte."""
    import torch

    from maskmarginal.masking import iter_batches

    class _Tok:
        def __call__(self, texts, return_tensors=None, padding=None, truncation=None,
                     max_length=None):
            ids = [[1] + [5 + (ord(c) % 20) for c in t] + [2] for t in texts]
            width = max(len(r) for r in ids)
            ids = [r + [0] * (width - len(r)) for r in ids]
            return {"input_ids": torch.tensor(ids)}

    class _Spec:
        tokenizer = _Tok()
        spaced = False
        max_len = 64

        def encode_batch(self, seqs, max_len=None):
            return _Tok()([s for s in seqs], return_tensors="pt", padding=True,
                          truncation=True, max_length=max_len or self.max_len)

    tok = _Tok()
    ns = {"torch": torch, "tok": tok, "SPACED": False, "CFG": {"max_len": 64},
          "len": len, "range": range}
    exec(lift(notebook_source, "make_batches"), ns)

    seqs = ["ACDEFG", "HIKLMNPQ", "RSTV", "WYACDE", "FGHIKL", "MNPQRS", "TVWY"]
    for bs in (2, 3, 8):
        for seed in (0, 4):
            w = list(ns["make_batches"](seqs, bs, torch.Generator().manual_seed(seed)))
            g = list(iter_batches(seqs, bs, torch.Generator().manual_seed(seed), _Spec()))
            assert len(g) == len(w), f"bs={bs} seed={seed}: batch count differs"
            for bw, bg in zip(w, g):
                assert (
                    bg["input_ids"].numpy().tobytes()
                    == bw["input_ids"].numpy().tobytes()
                ), f"bs={bs} seed={seed}: batch contents differ"
