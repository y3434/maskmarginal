"""Tier 4 -- property tests.  No fixtures, no network, always runnable.

These are the invariants the library promises, several of them pinning behaviour that is
*surprising* so that it is documented rather than discovered: the frameshift blindness of
:func:`~maskmarginal.positional_identity`, the order dependence of
:func:`~maskmarginal.greedy_clusters`, and the exact truncation boundary.

The scoring properties use a tiny fake model rather than a real checkpoint, so this tier
runs offline.  A fake is adequate here because the properties under test are about the
harness's arithmetic and control flow, not about the model's predictions.
"""

from __future__ import annotations

import numpy as np
import pytest

from maskmarginal import (
    MaskedLMScorer,
    TokenizerSpec,
    TruncatedSequenceError,
    delta_pll,
    extract_cdr3,
    greedy_clusters,
    pll,
    positional_identity,
    score_variants,
    sequence_logprobs,
    window_identity,
)

pytestmark = pytest.mark.tier4


# ------------------------------------------------- positional_identity defects


def test_positional_identity_is_frameshift_blind():
    """**Pinned on purpose.**  One inserted residue destroys the whole measure.

    ``"ACDEACDEACDE"`` is a prefix-shift away from ``"XACDEACDEACDE"``: the shorter is
    contained in the longer, verbatim, at offset 1.  Every residue of one appears in the
    other.  This measure reports **0.0**, because the two share no *index*.

    That is a 100% -> 0% deflation from one residue of length difference.  The study
    measured the same effect on real sequences and recorded it at
    ``scripts/make_notebook_13.py:806-809``: over its 239 sequences, 1,154 pairs that
    this measure scores below 0.80 are >= 0.80 gapped, worst case 100% gapped against
    7.2% here.

    This assertion exists so that nobody "fixes"
    :func:`~maskmarginal.positional_identity`.  The study's published cluster counts and
    component counts were computed with this behaviour; changing it changes them.  The
    error direction is deflation, which is the safe direction for a leakage guard -- it
    can miss a related pair, it cannot invent one.
    """
    short, shifted = "ACDEACDEACDE", "XACDEACDEACDE"
    assert short in shifted, "the test fixture is not actually a pure prefix shift"
    assert positional_identity(short, shifted) == 0.0
    # The window measure, which exists for exactly this reason, recovers it completely.
    assert window_identity(short, shifted) == 1.0


def test_positional_identity_divides_by_the_longer_length():
    """The second defect: a length difference is charged as mismatch.

    ``"AAAA"`` vs ``"AAAAA"`` agree at all four comparable positions, but the result is
    ``4/5``, not ``4/4``.
    """
    assert positional_identity("AAAA", "AAAAA") == 4 / 5
    assert window_identity("AAAA", "AAAAA") == 1.0


def test_positional_identity_is_symmetric_and_bounded():
    rng = np.random.default_rng(0)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    for _ in range(50):
        a = "".join(rng.choice(alphabet, int(rng.integers(5, 30))))
        b = "".join(rng.choice(alphabet, int(rng.integers(5, 30))))
        v = positional_identity(a, b)
        assert v == positional_identity(b, a)
        assert 0.0 <= v <= 1.0


def test_identity_of_a_sequence_with_itself_is_one():
    for s in ("A", "QVQLVESGGG", "ACDEFGHIKLMNPQRSTVWY"):
        assert positional_identity(s, s) == 1.0
        assert window_identity(s, s) == 1.0


def test_window_identity_handles_empty_and_degenerate_input():
    assert window_identity("", "AAAA") == 0.0
    assert window_identity("AAAA", "") == 0.0
    assert window_identity("", "") == 0.0


# ------------------------------------------------- greedy_clusters properties


def test_greedy_clusters_is_order_dependent():
    """**Pinned on purpose.**  The result depends on input order.

    The first sequence of each cluster becomes its only representative; later members are
    never compared with one another.  So reversing the input can change the number of
    clusters.  Asserted here so the behaviour is documented rather than discovered by
    somebody wondering why two runs disagree.

    (On the study's own 210 positives at 0.80 the counts are 67 in file order and 65
    reversed; tier 2 covers that with the real data.)
    """
    seqs = ["AAAAAAAAAA", "AAAAAAAAAB", "AAAAAAAABB"]
    fwd = greedy_clusters(seqs, 0.85)
    rev = greedy_clusters(list(reversed(seqs)), 0.85)
    # 0.85 over length 10 means >= 8.5, i.e. >= 9 matches.
    assert fwd.tolist() == [0, 0, 1]
    assert rev.tolist() == [0, 0, 1]
    # A case where the counts genuinely differ:
    seqs2 = ["AAAAAAAAAA", "AAAAAAAABB", "AAAAAAAAAB"]
    assert len(set(greedy_clusters(seqs2, 0.85).tolist())) == 2
    assert len(set(greedy_clusters(list(reversed(seqs2)), 0.85).tolist())) == 1


def test_greedy_clusters_assigns_every_sequence_exactly_once():
    rng = np.random.default_rng(1)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    seqs = ["".join(rng.choice(alphabet, 20)) for _ in range(30)]
    a = greedy_clusters(seqs, 0.5)
    assert len(a) == len(seqs)
    assert set(a.tolist()) == set(range(len(set(a.tolist()))))


def test_greedy_clusters_at_threshold_zero_is_one_cluster():
    assert len(set(greedy_clusters(["ABC", "DEF", "GHI"], 0.0).tolist())) == 1


def test_greedy_clusters_at_threshold_above_one_is_all_singletons():
    seqs = ["ABC", "ABC", "DEF"]
    assert greedy_clusters(seqs, 1.01).tolist() == [0, 1, 2]


# ----------------------------------------------------------- a tiny fake model


class _FakeTokenizer:
    """One token per residue plus [CLS]/[SEP].  Deterministic, offline, tiny."""

    _RES = "ACDEFGHIKLMNPQRSTVWY"
    cls_token_id, sep_token_id, pad_token_id, mask_token_id, unk_token_id = 0, 1, 2, 3, 4
    all_special_ids = [0, 1, 2, 3, 4]

    def __init__(self):
        self._ids = {r: 5 + i for i, r in enumerate(self._RES)}

    def __len__(self):
        return 5 + len(self._RES)

    def convert_tokens_to_ids(self, tok):
        return self._ids.get(tok, self.unk_token_id)

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None,
                 padding=False):
        import torch

        seqs = [text] if isinstance(text, str) else list(text)
        rows = []
        for s in seqs:
            body = [self._ids.get(c, self.unk_token_id) for c in s if c != " "]
            if truncation and max_length is not None:
                # Real HuggingFace tokenizers truncate the BODY and keep both special
                # tokens -- verified against NaturalAntibody/nanoBERT at max_length=20,
                # where 18 residues fit and a 19-residue input also yields 18. Getting
                # this wrong in the fake would make the boundary test assert the wrong
                # boundary.
                body = body[: max(0, max_length - 2)]
            ids = [self.cls_token_id] + body + [self.sep_token_id]
            rows.append(ids)
        if padding:
            w = max(len(r) for r in rows)
            rows = [r + [self.pad_token_id] * (w - len(r)) for r in rows]
        t = torch.tensor(rows)
        return {"input_ids": t}


class _FakeModel:
    """Emits deterministic logits that depend on position and token id."""

    class _Cfg:
        hidden_size = 8
        num_hidden_layers = 1
        vocab_size = 999  # deliberately WRONG, as a PEFT-proxied .config can be

    config = _Cfg()

    def __init__(self, vocab=25):
        self.vocab = vocab

    def parameters(self):
        import torch

        return iter([torch.zeros(1)])

    def to(self, _dev):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids=None):
        import torch

        b, L = input_ids.shape
        pos = torch.arange(L, dtype=torch.float32).view(1, L, 1)
        vid = torch.arange(self.vocab, dtype=torch.float32).view(1, 1, self.vocab)
        logits = torch.sin(pos * 0.7 + vid * 0.31) + 0.01 * input_ids.unsqueeze(-1)
        return type("Out", (), {"logits": logits})()


@pytest.fixture
def fake_scorer():
    pytest.importorskip("torch")
    tok = _FakeTokenizer()
    spec = TokenizerSpec(tok, max_len=64, spaced=False)
    return MaskedLMScorer(_FakeModel(len(tok)), spec, device="cpu", batch_size=8)


# ------------------------------------------------------- scoring properties


def test_pll_equals_mean_of_sequence_logprobs_bitwise(fake_scorer):
    """``pll == sequence_logprobs(...)[0].mean()``, to the bit.

    Not approximately.  ``pll`` is *defined* as that mean, and a tolerance here would
    permit it to drift into being something else.
    """
    for seq in ("ACDEFGHIKL", "A", "ACDEFGHIKLMNPQRSTVWY" * 2):
        lp, _ = sequence_logprobs(fake_scorer, seq)
        assert pll(fake_scorer, seq) == float(lp.mean())


def test_sequence_logprobs_dtypes_are_load_bearing(fake_scorer):
    """``out`` float64, ``rows`` float32.  Widening ``rows`` changes published numbers."""
    out, rows = sequence_logprobs(fake_scorer, "ACDEFGHIKL", keep_rows=True)
    assert out.dtype == np.float64, f"out is {out.dtype}, must be float64"
    assert rows.dtype == np.float32, f"rows is {rows.dtype}, must be float32"
    assert rows.shape[0] == out.shape[0] == 10


def test_rows_width_comes_from_the_logits_not_the_config(fake_scorer):
    """``rows`` is sized from ``lp.shape[-1]``, never ``model.config.vocab_size``.

    The fake model's ``config.vocab_size`` is deliberately 999 while its logits are 25
    wide, which is what a PEFT-wrapped model looks like when it proxies ``.config``
    through to a base whose vocabulary was resized.
    """
    _, rows = sequence_logprobs(fake_scorer, "ACDEFG", keep_rows=True)
    assert fake_scorer.model.config.vocab_size == 999
    assert rows.shape[1] == 25, (
        f"rows is {rows.shape[1]} wide; it must come from the logits (25), not from "
        f"config.vocab_size (999)"
    )


def test_keep_rows_false_returns_none(fake_scorer):
    out, rows = sequence_logprobs(fake_scorer, "ACDEFG", keep_rows=False)
    assert rows is None and out.shape == (6,)


def test_batching_does_not_change_the_result(fake_scorer):
    """Batch size is a throughput knob only."""
    seq = "ACDEFGHIKLMNPQRST"
    ref, _ = sequence_logprobs(fake_scorer, seq, batch_size=1)
    for bs in (2, 3, 5, 64):
        got, _ = sequence_logprobs(fake_scorer, seq, batch_size=bs)
        assert got.tobytes() == ref.tobytes(), f"batch_size={bs} changed the result"


# ------------------------------------------------------ the truncation boundary


def test_truncation_boundary_is_exactly_at_max_len():
    """A sequence of ``max_len - 2`` residues scores; ``max_len - 1`` raises.

    Two special tokens are added, so ``max_len`` tokens hold exactly ``max_len - 2``
    residues.  This test pins both sides of that boundary, because an off-by-one here is
    the difference between an error and a silently truncated score.
    """
    pytest.importorskip("torch")
    tok = _FakeTokenizer()
    max_len = 20
    spec = TokenizerSpec(tok, max_len=max_len, spaced=False)
    scorer = MaskedLMScorer(_FakeModel(len(tok)), spec, device="cpu")

    fits = "A" * (max_len - 2)
    out, _ = sequence_logprobs(scorer, fits)
    assert len(out) == max_len - 2

    one_too_many = "A" * (max_len - 1)
    with pytest.raises(TruncatedSequenceError) as exc:
        sequence_logprobs(scorer, one_too_many, label="too_long")
    assert exc.value.n_residues == max_len - 1
    assert exc.value.max_len == max_len
    assert exc.value.n_scorable == max_len - 2
    assert "too_long" in str(exc.value)


def test_truncation_is_an_exception_not_an_assert():
    """The guard must survive ``python -O``, so it cannot be an ``assert``.

    Checked by reading the source: no bare ``assert`` may appear in the scoring path.
    """
    import inspect

    from maskmarginal import model, scoring

    for mod in (scoring, model):
        src = inspect.getsource(mod)
        for i, line in enumerate(src.splitlines(), 1):
            stripped = line.strip()
            assert not stripped.startswith("assert "), (
                f"{mod.__name__}:{i} uses a bare assert: {stripped!r}. assert vanishes "
                f"under python -O, which in a library means silently scoring a "
                f"truncated sequence."
            )


def test_max_len_has_no_default():
    """``max_len`` must be stated.  A default would silently truncate."""
    pytest.importorskip("torch")
    tok = _FakeTokenizer()
    with pytest.raises(TypeError):
        TokenizerSpec(tok)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MaskedLMScorer(_FakeModel(len(tok)), tok)  # no max_len
    with pytest.raises(ValueError):
        TokenizerSpec(tok, max_len=0)


def test_tokenizer_contract_is_checked():
    """A tokenizer that is not one-token-per-residue is refused, not tolerated."""
    pytest.importorskip("torch")
    from maskmarginal import TokenizerContractError

    class _BPE(_FakeTokenizer):
        def __call__(self, text, **kw):
            import torch

            s = text if isinstance(text, str) else text[0]
            n = max(1, len(s.replace(" ", "")) // 2)
            return {"input_ids": torch.tensor([[0] + [7] * n + [1]])}

    with pytest.raises(TokenizerContractError):
        TokenizerSpec(_BPE(), max_len=64, spaced=False)


# --------------------------------------------------------- delta / variants


def test_delta_pll_of_a_parent_against_itself_is_exactly_zero():
    assert delta_pll(-0.5, -0.5) == 0.0
    assert delta_pll(1.25, 1.25) == 0.0


def test_score_variants_parent_row_is_exactly_zero(fake_scorer):
    parent = "ACDEFGHIKL"
    rows = score_variants(
        fake_scorer,
        parent,
        {"P": parent, "V1": "ACDEFGHIKM"},
        tag="t",
        parent_name="P",
        single_position=True,
    )
    p = next(r for r in rows if r["name"] == "P")
    assert p["delta_pll"] == 0.0
    assert p["single_pos_marginal"] == 0.0


def test_score_variants_emits_measurement_columns_only(fake_scorer):
    """The column set is closed.  No affinity, no series, no region."""
    parent = "ACDEFGHIKL"
    rows = score_variants(fake_scorer, parent, {"V1": "ACDEFGHIKM"}, tag="t")
    assert set(rows[0]) == {"tag", "name", "n_positions", "pll", "delta_pll", "ppl"}

    rows = score_variants(
        fake_scorer, parent, {"V1": "ACDEFGHIKM"}, tag="t", single_position=True
    )
    assert set(rows[0]) == {
        "tag", "name", "n_positions", "pll", "delta_pll", "ppl",
        "pos1", "wt", "mt", "single_pos_marginal",
    }


def test_score_variants_delta_is_subtraction_of_reported_plls(fake_scorer):
    """ΔPLL in the output is exactly the reported PLLs subtracted."""
    parent = "ACDEFGHIKL"
    rows = score_variants(
        fake_scorer, parent, {"P": parent, "V1": "ACDEFGHIKM", "V2": "MCDEFGHIKL"},
        parent_name="P",
    )
    pll_par = next(r for r in rows if r["name"] == "P")["pll"]
    for r in rows:
        if r["name"] != "P":
            assert r["delta_pll"] == r["pll"] - pll_par


def test_score_variants_refuses_multi_substitution_under_single_position(fake_scorer):
    parent = "ACDEFGHIKL"
    with pytest.raises(ValueError, match="substitutions"):
        score_variants(
            fake_scorer, parent, {"V": "MMDEFGHIKL"}, single_position=True
        )
    with pytest.raises(ValueError, match="length"):
        score_variants(
            fake_scorer, parent, {"V": "ACDEFGHIK"}, single_position=True
        )


def test_single_position_marginal_sign_convention(fake_scorer):
    """``single_pos_marginal`` is ``log p(mt) - log p(wt)``: negative when wt is favoured."""
    parent = "ACDEFGHIKL"
    rows = score_variants(
        fake_scorer, parent, {"V": "ACDEFGHIKM"}, single_position=True
    )
    r = rows[0]
    assert r["pos1"] == 10 and r["wt"] == "L" and r["mt"] == "M"
    _, prows = sequence_logprobs(fake_scorer, parent, keep_rows=True)
    want = float(
        prows[9, fake_scorer.residue_ids["M"]] - prows[9, fake_scorer.residue_ids["L"]]
    )
    assert r["single_pos_marginal"] == want


# ------------------------------------------------------------ mask_batch props


def _fake_spec():
    pytest.importorskip("torch")
    return TokenizerSpec(_FakeTokenizer(), max_len=64, spaced=False)


def test_mask_batch_never_selects_a_special_id():
    """A special token is never chosen as a prediction target."""
    import torch

    from maskmarginal.masking import mask_batch

    spec = _fake_spec()
    for seed in range(10):
        ids = torch.randint(5, 25, (4, 12), generator=torch.Generator().manual_seed(seed))
        ids[:, 0] = spec.tokenizer.cls_token_id
        ids[:, -1] = spec.tokenizer.sep_token_id
        ids[1, 5] = spec.tokenizer.pad_token_id
        _, labels = mask_batch(ids, 0.9, torch.Generator().manual_seed(seed), spec)
        selected = labels != -100
        for sp in spec.special_ids:
            assert not bool((selected & (ids == sp)).any()), (
                f"seed {seed}: special id {sp} was selected as a target"
            )


def test_mask_batch_always_selects_at_least_one_target():
    """Even at ``prob=0``, where the sampled mask is empty, the fallback fires."""
    import torch

    from maskmarginal.masking import mask_batch

    spec = _fake_spec()
    for seed in range(5):
        ids = torch.randint(5, 25, (2, 10), generator=torch.Generator().manual_seed(seed))
        _, labels = mask_batch(ids, 0.0, torch.Generator().manual_seed(seed), spec)
        assert int((labels != -100).sum()) >= 1


def test_mask_batch_is_reproducible_under_a_seeded_generator():
    import torch

    from maskmarginal.masking import mask_batch

    spec = _fake_spec()
    ids = torch.randint(5, 25, (3, 14), generator=torch.Generator().manual_seed(0))
    a = mask_batch(ids, 0.15, torch.Generator().manual_seed(42), spec)
    b = mask_batch(ids, 0.15, torch.Generator().manual_seed(42), spec)
    assert a[0].numpy().tobytes() == b[0].numpy().tobytes()
    assert a[1].numpy().tobytes() == b[1].numpy().tobytes()
    c = mask_batch(ids, 0.15, torch.Generator().manual_seed(43), spec)
    assert a[0].numpy().tobytes() != c[0].numpy().tobytes()


def test_mask_batch_accepts_a_per_position_probability_tensor():
    """``prob`` may be a tensor broadcastable to ``ids.shape``, not only a float.

    The comparison is ``torch.rand(ids.shape) < prob``, so a per-position schedule works
    unchanged.  Here the left half is never selected and the right half always is.
    """
    import torch

    from maskmarginal.masking import mask_batch

    spec = _fake_spec()
    ids = torch.randint(5, 25, (2, 10), generator=torch.Generator().manual_seed(0))
    prob = torch.tensor([0.0] * 5 + [1.0] * 5).expand(2, 10)
    _, labels = mask_batch(ids, prob, torch.Generator().manual_seed(1), spec)
    sel = labels != -100
    assert not bool(sel[:, :5].any()), "positions with prob=0 were selected"
    assert bool(sel[:, 5:].all()), "positions with prob=1 were not all selected"


# --------------------------------------------------------------- cdr3 props


# ---------------------------------------------------------------------------
# A SYNTHETIC VHH scaffold.  Not a real antibody, and deliberately so.
#
# WHY IT IS SYNTHETIC -- please read before "improving" it.  The sequence these
# tests were originally written against is VHH A, SEQ ID NO: 4 of US patent
# 12,152,317 B2: claimed subject matter.  The ``licence_note`` column of
# ``data/external/vecthorus_us12152317_tfr1_vhh.csv`` records the terms --
# "granted US patent text, public record; sequences are claimed subject matter
# of US12152317B2 and their inclusion here grants no licence - research/
# benchmark use only".  ``maskmarginal`` ships under MIT, which would purport to
# grant rights over any sequence inlined in it, so no claimed sequence may
# appear anywhere in this package: not as a vendored fixture, not as a test
# constant, and not as a docstring example.
#
# So the scaffold below is constructed rather than copied.  It is a
# germline-style camelid VHH framework carrying exactly the landmarks these
# tests exercise:
#   * the conserved FR1 cysteine (IMGT Cys23, linear position 22);
#   * the FR3 cysteine that anchors CDR-H3 (IMGT Cys104, linear position 96);
#   * a canonical ``WGQGTQVTVSS`` FR4, so both the frozen ``WG[QRKAE]G`` anchor
#     and the relaxed ``[A-Z]{3}GTQVTVSS`` anchor resolve to the same W118;
#   * a 9-residue CDR-H3 that spells SYNTHETIC, so the loop the extractor
#     returns announces what it is.
#
# Checked against all 29 rows of the patent CSV: no exact match, and the longest
# substring it shares with any claimed sequence is 19 residues -- comfortably
# under the 30-residue fragment threshold.
#
# DO NOT swap this for a real VHH.  A well-meaning "fix" that pastes a published
# or patented sequence back in re-introduces the licensing defect this constant
# exists to prevent.
# ---------------------------------------------------------------------------
SYNTHETIC_VHH = (
    "QVQLQESGGGLVQAGGSLRLSCAAS"              # FR1    (IMGT Cys23 at linear 22)
    "GRPFTVNRMG"                             # CDR-H1
    "WYRQAPGKEREFVA"                         # FR2
    "AIRWHGGQTD"                             # CDR-H2
    "YADSVKGRFTISRDNAKNQVYLQMNSIKPEDTAVYYC"  # FR3    (IMGT Cys104 at linear 96)
    "SYNTHETIC"                              # CDR-H3
    "WGQGTQVTVSS"                            # FR4
)

#: The scaffold's framework through the end of CDR-H2: 59 residues.  Its only
#: cysteine is the FR1 one, far enough upstream that the 35-residue cap excludes
#: it, so a loop grafted onto this prefix is the only thing the regex can anchor
#: on.  Used by the cap test below.
SYNTHETIC_VHH_FRAMEWORK = SYNTHETIC_VHH[:59]


def test_extract_cdr3_returns_a_result_object_never_none():
    for seq in (SYNTHETIC_VHH, "GARBAGE", "", "AAAA"):
        r = extract_cdr3(seq, method="regex")
        assert r is not None
        assert hasattr(r, "loop") and hasattr(r, "reason") and hasattr(r, "definition")
        assert isinstance(r.loop, (str, type(None)))


def test_extract_cdr3_finds_the_known_loop():
    """The scaffold's CDR-H3 is known because it was constructed: it spells SYNTHETIC."""
    r = extract_cdr3(SYNTHETIC_VHH, method="regex")
    assert r.loop == "SYNTHETIC", f"got {r.loop!r}"
    assert r.scheme == "imgt"
    assert "105-117" in r.definition
    assert r.method == "regex/imgt-approx"
    assert r.confidence == "high"


def test_definition_is_stated_not_just_the_scheme():
    """A bare scheme name is insufficient provenance; the definition must be explicit.

    ANARCI and riot_na return different strings for what both call "Kabat CDR-H3", so
    recording only ``scheme="kabat"`` loses what is needed to compare two datasets.
    """
    r = extract_cdr3(SYNTHETIC_VHH, method="regex")
    assert r.definition and r.definition != r.scheme
    assert len(r.definition) > len(r.scheme) + 10


def test_validity_gate_refuses_non_v_domain_input():
    """Non-V-domain input is refused with a reason, not mined for a fictitious loop."""
    cases = {
        "": "empty_sequence",
        "acdefg": "not_uppercase",
        "ACDEF123": "non_amino_acid_characters",
        "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT":
            "looks_like_nucleotide_sequence",
        "ACDEFGHIK": "too_short_for_v_domain",
    }
    for seq, expect in cases.items():
        r = extract_cdr3(seq, method="regex")
        assert r.loop is None, f"{seq!r} produced a loop {r.loop!r}"
        assert r.reason is not None and r.reason.startswith(expect), (
            f"{seq!r}: reason {r.reason!r} does not start with {expect!r}"
        )


def test_failure_reasons_distinguish_missing_anchor_from_missing_cysteine():
    no_fr4 = SYNTHETIC_VHH.replace("WGQGTQVTVSS", "AAAAAAAAAAA")
    r = extract_cdr3(no_fr4, method="regex", relaxed_anchor=False)
    assert r.loop is None and r.reason == "no_fr4_anchor"


def test_relaxed_anchor_recovers_a_substituted_fr4():
    """The measured tier-2 fix: a point-substituted FR4 still carries ``GTQVTVSS``.

    ``RGQGTQVTVSS`` is the single commonest failing tail on AVIDa (1,070 sequences).
    """
    mutated = SYNTHETIC_VHH.replace("WGQGTQVTVSS", "RGQGTQVTVSS")
    frozen = extract_cdr3(mutated, method="regex", relaxed_anchor=False)
    relaxed = extract_cdr3(mutated, method="regex", relaxed_anchor=True)
    assert frozen.loop is None and frozen.reason == "no_fr4_anchor"
    assert relaxed.loop == "SYNTHETIC", f"relaxed anchor gave {relaxed.loop!r}"


def test_relaxed_anchor_does_not_change_the_definition_when_both_fire():
    """On a sequence the frozen anchor handles, the relaxed one must agree exactly.

    Measured over all 34,233 AVIDa sequences where both fire: **100.0000%** agreement.
    """
    for seq in (SYNTHETIC_VHH, SYNTHETIC_VHH.replace("WGQG", "WGKG")):
        a = extract_cdr3(seq, method="regex", relaxed_anchor=False)
        b = extract_cdr3(seq, method="regex", relaxed_anchor=True)
        if a.loop is not None:
            assert a.loop == b.loop, f"{a.loop!r} != {b.loop!r}"


def test_loop_length_at_the_cap_is_flagged_low_confidence():
    """At the cap the regex cannot tell a true cap-length loop from a truncated one.

    The 35-residue loop is grafted onto the synthetic scaffold's framework, so the only
    cysteine within the cap of the FR4 anchor is the grafted one.
    """
    long_loop = "C" + "A" * 35 + "WGQGTQVTVSS"
    seq = SYNTHETIC_VHH_FRAMEWORK + long_loop
    r = extract_cdr3(seq, method="regex", max_loop=35)
    assert r.loop is not None and len(r.loop) == 35
    assert r.confidence == "low"
    assert r.reason == "loop_length_at_cap"


def test_removing_the_cap_is_flagged_because_it_can_anchor_upstream():
    """``max_loop=None`` is permitted but never silently trusted.

    Measured: removing the cap changes the captured loop on 99.68% of AVIDa sequences,
    because ``re.search`` then anchors on the framework-1 cysteine.
    """
    r = extract_cdr3(SYNTHETIC_VHH, method="regex", max_loop=None)
    assert r.confidence == "low"
    assert r.reason == "no_length_cap_anchor_may_be_upstream_cysteine"
    # and it does indeed return the wrong, much longer span
    assert r.loop is not None and len(r.loop) > 20


def test_on_failure_raise_and_flag():
    from maskmarginal import CDR3ExtractionError

    assert extract_cdr3("GARBAGE", method="regex", on_failure="flag").loop is None
    with pytest.raises(CDR3ExtractionError):
        extract_cdr3("GARBAGE", method="regex", on_failure="raise")
    with pytest.raises(ValueError):
        extract_cdr3(SYNTHETIC_VHH, method="regex", on_failure="nonsense")


def test_attrition_census_counts_refusals_and_tests_the_label_balance():
    """The census is the point: a filter you have not measured is one you do not understand."""
    from maskmarginal import attrition_census

    good = [SYNTHETIC_VHH] * 20
    bad = [SYNTHETIC_VHH.replace("WGQGTQVTVSS", "AAAAAAAAAAA")] * 20
    seqs = good + bad
    labels = [1] * 10 + [0] * 10 + [1] * 18 + [0] * 2  # attrition skewed to label 1

    census = attrition_census(
        seqs, labels, method="regex", relaxed_anchor=False
    )
    assert census["n_in"] == 40
    assert census["n_out"] == 20
    assert census["n_refused"] == 20
    assert census["reasons"]["no_fr4_anchor"] == 20
    assert census["accept_rate"] == 0.5
    assert set(census["by_label"]) == {"0", "1"}
    assert census["by_label"]["1"]["accept_rate"] != census["by_label"]["0"]["accept_rate"]
    assert census["chi2"]["computed"] is True
    assert census["chi2"]["p"] < 0.05, (
        "a deliberately label-skewed attrition was not detected"
    )


def test_attrition_census_says_why_chi2_was_not_computed():
    """"Not computed" must never be mistakable for "not significant"."""
    from maskmarginal import attrition_census

    census = attrition_census([SYNTHETIC_VHH] * 5, [1] * 5, method="regex")
    assert census["chi2"]["computed"] is False
    assert "why" in census["chi2"]


def test_extract_cdr3_batch_drop_actually_drops():
    from maskmarginal import extract_cdr3_batch

    seqs = [SYNTHETIC_VHH, "GARBAGE", SYNTHETIC_VHH]
    assert len(extract_cdr3_batch(seqs, method="regex", on_failure="flag")) == 3
    assert len(extract_cdr3_batch(seqs, method="regex", on_failure="drop")) == 2
