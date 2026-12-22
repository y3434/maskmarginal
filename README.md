# PLMGauge

A masked-marginal pseudo-log-likelihood (ΔPLL) measurement harness for protein
language models, extracted from a pre-registered study of LoRA-adapted nanobody
(VHH) scoring.

**This package computes a quantity and its statistics. It does not predict
binding.**

In the study this came from, the target-adapted model arm ranked measured
affinities *worse* than its matched general-nanobody control — a result the
harness itself detected, under a kill switch committed before the data was seen.
ΔPLL is a measurement, not a screening score, and this library is deliberately
built so that it cannot be mistaken for one.

## What it does

Hand it any masked protein language model and a tokenizer, and it returns:

- `log p(true residue | rest of sequence)` at every position, by masking each
  position in turn — one batched forward pass per sequence
- whole-sequence pseudo-log-likelihood as a **mean** log probability, and ΔPLL
  as a difference of those means
- a single-position marginal read off the parent's own masked row, as a
  secondary quantity that cannot see epistasis
- the paired statistics needed to decide whether a difference between two models
  is real: Spearman ρ with degeneracy guards, permutation p-values, a computed
  signed-rank floor, a paired bootstrap, and partial correlation
- sequence-identity measures and greedy identity clustering, for building
  cluster-disjoint folds
- CDR-H3 extraction, layered: exact IMGT numbering where a numbering tool is
  installed, a labelled regex heuristic where it is not, and a report of the
  disagreement when both are available

## Install

Not on PyPI yet. Install from source:

```bash
pip install git+https://github.com/y3434/PLMGauge.git
```

Extras, all optional:

```bash
pip install "plmgauge[torch] @ git+https://github.com/y3434/PLMGauge.git"       # transformers, for from_pretrained()
pip install "plmgauge[alignment] @ git+https://github.com/y3434/PLMGauge.git"   # biopython, for GappedIdentity
pip install "plmgauge[numbering] @ git+https://github.com/y3434/PLMGauge.git"   # riot_na, for exact IMGT CDR-H3
```

Or clone and install editable, which is what you want if you intend to run the
test suite:

```bash
git clone https://github.com/y3434/PLMGauge.git
cd PLMGauge
pip install -e ".[test]"
pytest src/plmgauge/tests -q
```

The distribution and import name is `plmgauge`; the project is PLMGauge. Once it
is published the first command becomes `pip install plmgauge`.

> **Licence note on `[numbering]`.** `riot_na` is licensed for non-commercial
> use by non-commercial organizations. It is kept an optional extra precisely so
> that installing this package does not silently impose that restriction. The
> regex fallback has no such constraint.

## Quick start

```python
from plmgauge import MaskedLMScorer, pll, delta_pll, score_variants

scorer = MaskedLMScorer.from_pretrained(
    "NaturalAntibody/nanoBERT",
    max_len=160,            # required, no default — see below
)

pll(scorer, parent_sequence)
delta_pll(scorer, variant_sequence, parent_sequence)

df = score_variants(
    scorer,
    parent=parent_sequence,
    variants={"A1": seq1, "A2": seq2},
    single_position=True,
)
```

`score_variants` returns **measurement only** — `tag`, `name`, `n_positions`,
`pll`, `delta_pll`, `ppl`, and the single-position columns. Affinities, CDR
regions, series labels and any other annotation are yours to join on `name`. The
library computes; your study annotates.

### `max_len` has no default, on purpose

Truncation is this harness's one genuinely dangerous failure mode: a truncated
sequence must never be scored, because the masked-marginal mean is then taken
over a different number of positions. A library default would silently truncate
someone else's protein. `sequence_logprobs` returns `(None, None)` on
truncation and `pll` raises `TruncatedSequenceError`.

## Where it has signal

Measured on a 20-variant VHH affinity ladder, as Spearman ρ between ΔPLL and
measured log₁₀ Kd. **Negative is the expected direction** — higher sequence
likelihood corresponding to tighter binding.

Points are the mean of the per-seed ρ across 10 LoRA seeds; brackets give the
observed seed range (min–max), **not** a confidence interval. The unadapted arm
is a single deterministic run and so has no range.

| Subset | n | Unadapted | LoRA, TfR1 pool | LoRA, general pool |
|---|---:|---:|---:|---:|
| Alanine substitutions, mouse TfR | 8 | −0.238 | −0.350 [−0.405, −0.286] | **−0.502** [−0.643, −0.405] |
| Conservative substitutions, mouse TfR | 9 | +0.133 | +0.080 [−0.067, +0.217] | +0.073 [−0.117, +0.217] |
| All variants pooled, mouse TfR | 18 | −0.327 | −0.388 [−0.463, −0.309] | **−0.456** [−0.534, −0.387] |
| All variants pooled, human TfR | 20 | +0.147 | +0.096 [+0.014, +0.188] | +0.047 [−0.039, +0.153] |

Read honestly: the instrument recovers an affinity ordering for alanine
substitutions on the species the model was adapted to. It has **no signal** on
conservative substitutions — where the seed range crosses zero in both adapted
arms — and **none across species**. Those affinities are apparent Kd from
cell-surface flow cytometry, not SPR or BLI, so they fold in receptor density
and avidity from the detection sandwich.

## Known defects, stated rather than hidden

These are reproduced rather than fixed, because the package's first duty is to
reproduce the study it was extracted from. Each is documented at its call site.

- **`positional_identity` is ungapped.** It compares position *i* to position
  *i* only, and divides by `max(len)`. A near-copy shifted by one residue scores
  near zero; a perfect subsequence of a longer sequence cannot exceed the length
  ratio. Over the originating study's own 8,400-pair leakage set it understates
  alignment identity by **+0.332 on average**, and alignment identity was never
  once lower than the ungapped figure. Both defects deflate, which for a leakage
  guard is the false-negative direction — it fragments clusters and can place
  near-duplicates in different "cluster-disjoint" folds. Use
  `max_identity_to_pool`, which reports every measure side by side and keys the
  decision on the strictest available one.
- **`greedy_clusters` is order-dependent.** Permuting the input can change the
  cluster count. This is asserted in the test suite so that it is documented
  rather than discovered.
- **`partial_spearman` returns a slightly anti-conservative p-value.** It takes
  its p from `scipy.stats.pearsonr`, which uses n−2 degrees of freedom; a
  first-order partial correlation needs n−3. Reproduced as-is for fidelity;
  `partial_spearman_corrected` returns the corrected p.
- **The regex CDR-H3 fallback is a heuristic, and labelled as one.** Its capture
  group is, by construction, exactly IMGT CDR3 (105–117), and it agrees with
  real IMGT numbering on **99.19%** of a 38,599-sequence benchmark wherever it
  fires. The weakness is not
  the definition but the anchor: a hard-coded `WG[QRKAE]G` motif fails whenever
  FR4 carries a point substitution, which accounted for 4,228 of its 4,366
  failures on a 38,599-sequence benchmark. Extraction failures are returned as
  values with a `reason`, never as `None`, and dropping them is opt-in.

## Data

**No sequence or affinity data ships with this package.** Test fixtures are read
in place from the originating study's results, or skipped with an explicit
reason. The affinity ladder derives from granted US patent 12,152,317 B2, whose
sequences are claimed subject matter; their use in the originating study grants
no licence, and redistributing them under MIT would purport to grant one.

Tiers of the test suite that need no data — the property tests — run anywhere.

## Paper

`paper/plmgauge-paper.html` is a preprint describing the harness: the estimator and
its conventions, the design decisions above with the reasoning spelled out, the
statistics layer, the CDR-H3 attrition census, the validation against the originating
study, and the known defects with their measurements. Build a PDF with
`python paper/build_pdf.py` (needs `playwright`). The PDF is gitignored along with
every other `*.pdf`, because that ignore rule exists to stop data files escaping and
is not worth weakening for one document.

## Origin

Extracted from the measurement harness of a pre-registered study on de novo
design of TfR1 apical-domain-binding VHH nanobodies, run on free-tier compute.
The statistics here exist because that study needed to know whether its own
adaptation had actually done anything, and the answer turned out to be no.

## Licence

MIT. See `LICENSE`.
