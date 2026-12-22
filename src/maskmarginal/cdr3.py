"""Layered CDR-H3 extraction, with its own attrition made visible.

What the frozen regex actually is
---------------------------------
The study's regex is::

    C([A-Z]{3,35}?)(?=WG[QRKAE]G)

It is tempting to call this a *wrong definition* of CDR3.  It is not.  By construction
it captures the residues strictly between the conserved cysteine and the conserved
tryptophan that bracket the loop, which is **exactly IMGT CDR3 (positions 105-117)**.
Measured against real IMGT numbering (``riot_na``) over all 38,599 unique VHH in
``data/raw/avida/AVIDa-hIL6.csv``, it agrees on **99.19%** of the sequences where both
produce a loop (33,897 of 34,173).  An auditor measured **99.64%** on the 840-sequence
study set.

So the definition is right.  What is brittle is the **anchor-finder**: the two literal
motifs it uses to locate that definition's boundaries.

How the anchor-finder fails
---------------------------
On AVIDa the frozen regex fires on 34,233 of 38,599 unique VHH -- it **drops 11.31%**.
The attrition is **not random with respect to the label**: it accepts 89.00% of
non-binders but only 86.31% of binders, chi-squared = 28.04, **p = 1.19e-07**.  A
dataset filtered by this regex is a dataset whose class balance has been quietly moved.

The cause is specific and measurable: **4,228 of the 4,366 failures contain no
``WG[QRKAE]G`` anywhere**.  Their FR4 carries a point substitution.  The commonest
tails among them, measured::

    RGQGTQVTVSS  1070    WGLGTQVTVSS   234    CGQGTQVTVSS    92
    VDKGTQVTVSS   326    WDQGTQVTVSS   139    WSQGTQVTVSS    86
    RSQGTQVTVSS   313    LGQGTQVTVSS   118    YGQGTQVTVSS    82
    WGPGTQVTVSS   250    WDKGTQVTVSS   117    SGQGTQVTVSS    78

Every one of them still carries the more conserved downstream ``GTQVTVSS``.  A real
numberer recovers **99.29%** of the regex's failures, so these are not malformed
sequences -- they are V domains the anchor could not find.

The ``{3,35}`` cap is load-bearing in a way that is easy to miss
---------------------------------------------------------------
True IMGT CDR3 length on AVIDa reaches **44**, so the cap is genuinely exceeded -- but
only by **2 of 38,599** sequences.  The cap's real job turns out to be something else:
it is also the **anchor disambiguator**.  ``re.search`` finds the *leftmost* match, and
the leftmost cysteine in a V domain is the framework-1 cysteine (IMGT 23), roughly 91
residues upstream of FR4.  The ``35`` is what stops the match starting there.

Measured: simply removing the cap changes the captured loop on **99.68%** of sequences
(33,115 of 33,221 where both fire) -- it silently returns the whole FR1-to-FR4 span.
Raising it degrades gradually, because 119 heavily truncated sequences have their FR1
cysteine within 44 residues of FR4::

    cap  agreement with the frozen regex (where both fire)
     35  100.0000%      44   99.7926%      55   99.2405%
     40   99.9036%      48   99.5385%      60   97.3710%

So "raise the cap" is not a free fix.  This module keeps 35 as the default, exposes it,
and **flags** the boundary case instead of guessing past it.

What this module does about all that
------------------------------------
Three tiers, selected by ``method``:

1. ``"riot_na"`` -- exact IMGT numbering via the optional :mod:`riot_na` package.
   Lazily imported.  ``riot_na`` is **non-commercial-licensed**, which is why it is an
   optional extra and not a dependency; see :mod:`maskmarginal.errors`.
2. ``"regex"`` -- the labelled heuristic, with three fixes that **cannot change the
   definition**:

   * **A relaxed FR4 anchor**, measured rather than guessed.  Adding
     ``(?=[A-Z]{3}GTQVTVSS)`` as an alternative lookahead lifts coverage from 88.69% to
     **99.03%** with **100.0000% agreement** with the frozen regex on every sequence
     where both fire (34,233 of 34,233) -- a strictly additive change.  Agreement with
     real IMGT is 99.08% over 38,162 sequences, against the frozen regex's 99.19% over
     34,173: the same definitional fidelity over 3,989 more sequences, giving
     **37,811 correct loops against 33,897**.  Crucially it **removes the
     label-correlated attrition**: accept rates become 99.01% / 99.21%, chi-squared p
     = **0.2357**.
   * **The length cap is a parameter**, defaulting to the study's 35, and a loop whose
     length lands exactly *on* the cap is returned with ``confidence="low"`` and
     ``reason="loop_length_at_cap"`` -- at that boundary the regex cannot tell a true
     cap-length loop from a truncated longer one.
   * **A validity gate**, so non-V-domain input is *refused* rather than mined for a
     fictitious loop.

3. ``"auto"`` (the default) -- use ``riot_na`` when importable, fall back to the regex
   otherwise, and when **both** are available report their **disagreement** rather than
   silently preferring one.  See ``report_disagreement``.

Failure is a value, never ``None``
----------------------------------
:func:`extract_cdr3` always returns a :class:`CDR3Result`.  Never ``None``, never a bare
string.  A failure is a result with ``loop=None`` and a ``reason`` you can count.  That
is what makes :func:`attrition_census` possible, and the census is the point: the study
found its own label-correlated attrition only because somebody thought to look.  Here
looking is the default.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .errors import CDR3ExtractionError, NumberingUnavailableError

__all__ = [
    "CDR3Result",
    "extract_cdr3",
    "extract_cdr3_batch",
    "attrition_census",
    "FROZEN_CDR3_RE",
    "FROZEN_FR4_RE",
    "RELAXED_FR4_PATTERN",
    "DEFAULT_MAX_LOOP",
]

#: The study's frozen regex, verbatim.  ``scripts/make_notebook_13.py`` and nine sibling
#: scripts compile exactly this; e.g. ``scripts/count_components.py:30``.
FROZEN_CDR3_RE = re.compile(r"C([A-Z]{3,35}?)(?=WG[QRKAE]G)")

#: The frozen FR4 anchor on its own (``scripts/make_notebook_09.py:618``).
FROZEN_FR4_RE = re.compile(r"WG[QRKAE]G")

#: The relaxed FR4 anchor.  ``[A-Z]{3}GTQVTVSS`` places the lookahead exactly three
#: residues before ``G121``, i.e. at ``W118`` -- the same boundary the frozen anchor
#: finds, reached from the more conserved downstream motif.  ``GTQVTVSS`` is present in
#: 96.81% of unique AVIDa VHH against ``WG[QRKAE]G``'s 88.69%; the union reaches 99.03%.
RELAXED_FR4_PATTERN = r"WG[QRKAE]G|[A-Z]{3}GTQVTVSS"

#: The study's loop-length cap.  See the module docstring: this is also the anchor
#: disambiguator, which is why it is not simply raised.
DEFAULT_MAX_LOOP = 35

#: Minimum loop length, from the frozen regex's ``{3,`` lower bound.
MIN_LOOP = 3

_AA = set("ACDEFGHIKLMNPQRSTVWY")
_AMBIGUOUS = set("XBZJUO")

_RELAXED_ANCHOR_RE = re.compile(RELAXED_FR4_PATTERN)


def _relaxed_cdr3_re(max_loop: int | None) -> re.Pattern:
    """Build the relaxed extractor at a given cap.  ``None`` removes the cap entirely.

    Removing the cap is permitted but is almost never what you want -- see the module
    docstring; it changes the captured loop on 99.68% of sequences.
    """
    if max_loop is None:
        quant = f"{{{MIN_LOOP},}}?"
    else:
        quant = f"{{{MIN_LOOP},{max_loop}}}?"
    return re.compile(rf"C([A-Z]{quant})(?=(?:{RELAXED_FR4_PATTERN}))")


@dataclass
class CDR3Result:
    """The outcome of one CDR-H3 extraction.  Failure is a value, not ``None``.

    Attributes
    ----------
    sequence:
        The input, unchanged.
    loop:
        The extracted loop, or ``None`` on failure.
    scheme:
        The numbering scheme, e.g. ``"imgt"``.
    definition:
        **The region definition, stated explicitly** -- e.g.
        ``"IMGT CDR3, positions 105-117"``.  A bare scheme name is insufficient
        provenance: ANARCI and ``riot_na`` return *different strings* for what both call
        "Kabat CDR-H3", because they disagree about the boundary residues.  Recording
        only ``scheme="kabat"`` loses the information needed to compare two datasets.
    method:
        Which tier produced it: ``"riot_na/imgt"`` or ``"regex/imgt-approx"``.  Recorded
        **per sequence**, because ``"auto"`` can fall back mid-batch and a column of
        mixed provenance that claims one method is worse than no column.
    confidence:
        ``"exact"`` (a real numberer), ``"high"`` (regex, unambiguous), ``"low"``
        (regex, at a boundary it cannot resolve), or ``"none"`` (failed).
    reason:
        Why it failed, or which caveat applies.  ``None`` when the result is clean.
    """

    sequence: str
    loop: str | None
    scheme: str
    definition: str
    method: str
    confidence: str
    reason: str | None = None
    extras: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.loop is not None

    def __bool__(self) -> bool:
        """``bool(result)`` is whether a loop was extracted.

        Defined so that ``if result:`` reads correctly -- but note that ``result`` is
        always truthy as an *object*, which is exactly why this method exists.
        """
        return self.ok

    def __len__(self) -> int:
        return len(self.loop) if self.loop is not None else 0

    def as_dict(self) -> dict:
        return {
            "loop": self.loop,
            "length": len(self),
            "scheme": self.scheme,
            "definition": self.definition,
            "method": self.method,
            "confidence": self.confidence,
            "reason": self.reason,
        }


# -- the validity gate --------------------------------------------------------


def _validity_reason(sequence: str, *, min_domain_len: int) -> str | None:
    """Return a refusal reason for non-V-domain input, or ``None`` if it looks like one.

    This is the gate that stops the extractor mining a fictitious loop out of something
    that is not an antibody variable domain.  Without it, any string containing a ``C``
    and a plausible motif yields a confident-looking answer.

    Deliberately permissive about *which* V domain: it checks architecture, not species
    or family.
    """
    if not sequence:
        return "empty_sequence"
    if not sequence.isupper():
        return "not_uppercase"
    bad = set(sequence) - _AA - _AMBIGUOUS
    if bad:
        return f"non_amino_acid_characters:{''.join(sorted(bad))}"
    if set(sequence) <= set("ACGTU"):
        # Every residue is also a nucleotide letter -- almost certainly a DNA/RNA string
        # fed in by mistake.  A real V domain contains residues outside that alphabet.
        return "looks_like_nucleotide_sequence"
    if len(sequence) < min_domain_len:
        return f"too_short_for_v_domain:{len(sequence)}<{min_domain_len}"
    if "C" not in sequence:
        return "no_cysteine"
    return None


# -- tier 1: exact numbering --------------------------------------------------

_RIOT: Any = None
_RIOT_TRIED = False


def _get_riot() -> Any:
    """Lazily build and cache a ``riot_na`` numberer, or raise.

    Cached at module level because constructing it loads reference germline databases
    and takes a second or two; it is stateless with respect to the query.
    """
    global _RIOT, _RIOT_TRIED
    if _RIOT is not None:
        return _RIOT
    if _RIOT_TRIED:
        raise NumberingUnavailableError(
            "riot_na is not installed. Install the extra: "
            "pip install maskmarginal[numbering]  (note: riot_na is NON-COMMERCIAL "
            "licensed, which is why it is not a dependency)"
        )
    _RIOT_TRIED = True
    try:
        from riot_na import create_riot_aa
    except ImportError as exc:
        raise NumberingUnavailableError(
            "riot_na is not installed. Install the extra: "
            "pip install maskmarginal[numbering]  (note: riot_na is NON-COMMERCIAL "
            "licensed, which is why it is not a dependency)"
        ) from exc
    _RIOT = create_riot_aa()
    return _RIOT


def riot_na_available() -> bool:
    """Whether the exact numbering tier can run."""
    try:
        _get_riot()
        return True
    except NumberingUnavailableError:
        return False


def _extract_riot(sequence: str, scheme: str, header: str) -> CDR3Result:
    from riot_na import Scheme

    definition = f"{scheme.upper()} CDR3 (riot_na region boundaries)"
    if scheme == "imgt":
        definition = "IMGT CDR3, positions 105-117 (riot_na)"
    try:
        entry = _get_riot().run_on_sequence(
            header, sequence, scheme=getattr(Scheme, scheme.upper())
        )
    except Exception as exc:
        return CDR3Result(
            sequence, None, scheme, definition, "riot_na/" + scheme, "none",
            f"riot_na_error:{type(exc).__name__}",
        )
    loop = getattr(entry, "cdr3_aa", None)
    if not loop:
        return CDR3Result(
            sequence, None, scheme, definition, "riot_na/" + scheme, "none",
            "riot_na_no_cdr3",
            extras={"locus": getattr(entry, "locus", None)},
        )
    return CDR3Result(
        sequence, loop, scheme, definition, "riot_na/" + scheme, "exact", None,
        extras={
            "locus": getattr(entry, "locus", None),
            "v_call": getattr(entry, "v_call", None),
            "j_call": getattr(entry, "j_call", None),
            "productive": getattr(entry, "productive", None),
        },
    )


# -- tier 2: labelled regex heuristic -----------------------------------------


def _extract_regex(
    sequence: str,
    *,
    relaxed_anchor: bool,
    max_loop: int | None,
    min_domain_len: int,
) -> CDR3Result:
    method = "regex/imgt-approx"
    definition = (
        "IMGT CDR3, positions 105-117 (approximated by the C104/W118 motif anchors; "
        "definition exact by construction, anchor-finder heuristic)"
    )
    bad = _validity_reason(sequence, min_domain_len=min_domain_len)
    if bad is not None:
        return CDR3Result(sequence, None, "imgt", definition, method, "none", bad)

    rx = _relaxed_cdr3_re(max_loop) if relaxed_anchor else (
        FROZEN_CDR3_RE if max_loop == DEFAULT_MAX_LOOP
        else re.compile(
            rf"C([A-Z]{{{MIN_LOOP},{max_loop}}}?)(?=WG[QRKAE]G)" if max_loop is not None
            else rf"C([A-Z]{{{MIN_LOOP},}}?)(?=WG[QRKAE]G)"
        )
    )
    m = rx.search(sequence)
    if m is None:
        anchor = _RELAXED_ANCHOR_RE if relaxed_anchor else FROZEN_FR4_RE
        if anchor.search(sequence) is None:
            reason = "no_fr4_anchor"
        else:
            reason = "fr4_anchor_found_but_no_upstream_cysteine_within_cap"
        return CDR3Result(sequence, None, "imgt", definition, method, "none", reason)

    loop = m.group(1)
    confidence, reason = "high", None
    if max_loop is not None and len(loop) == max_loop:
        # At the cap the regex cannot distinguish a genuine cap-length loop from a
        # longer one that was truncated to fit.  Measured: true IMGT CDR3 on AVIDa
        # reaches 44, so this is a real ambiguity, not a theoretical one.
        confidence, reason = "low", "loop_length_at_cap"
    elif max_loop is None:
        confidence, reason = "low", "no_length_cap_anchor_may_be_upstream_cysteine"
    return CDR3Result(
        sequence, loop, "imgt", definition, method, confidence, reason,
        extras={"match_start": m.start(), "anchor_at": m.end()},
    )


# -- the public entry point ---------------------------------------------------


def extract_cdr3(
    sequence: str,
    *,
    method: str = "auto",
    scheme: str = "imgt",
    on_failure: str = "flag",
    relaxed_anchor: bool = True,
    max_loop: int | None = DEFAULT_MAX_LOOP,
    min_domain_len: int = 60,
    report_disagreement: bool = True,
    header: str = "query",
) -> CDR3Result:
    """Extract CDR-H3 from one sequence.  **Always returns a** :class:`CDR3Result`.

    Parameters
    ----------
    method:
        ``"auto"`` (default) -- exact numbering when available, regex otherwise;
        ``"riot_na"`` -- exact only, raising if unavailable;
        ``"regex"`` -- heuristic only, never importing ``riot_na``.
    scheme:
        Numbering scheme for the exact tier.  ``"imgt"`` is the default and the only one
        the regex tier approximates.  Whatever you pass, the **definition** is recorded
        in the result; do not rely on the scheme name alone as provenance.
    on_failure:
        ``"flag"`` (default) -- return a result with ``loop=None`` and a ``reason``;
        ``"raise"`` -- raise :class:`~maskmarginal.errors.CDR3ExtractionError`;
        ``"drop"`` -- same as ``"flag"`` here (one sequence cannot be dropped); it is
        :func:`extract_cdr3_batch` that drops.
    relaxed_anchor:
        Use the measured relaxed FR4 anchor.  ``False`` reproduces the study's frozen
        regex exactly, including its 11.31% label-correlated attrition.
    max_loop:
        Loop-length cap.  ``None`` removes it -- read the module docstring first.
    report_disagreement:
        In ``"auto"`` mode, when **both** tiers are available, run both and record the
        regex's answer and whether it differs, in ``result.extras``.  Never silently
        prefers one: the exact answer is returned, and the disagreement is surfaced.

    Examples
    --------
    The query below is a **synthetic VHH scaffold**, not a real antibody: a
    germline-style camelid framework carrying the landmarks this extractor keys on --
    the FR1 cysteine (IMGT Cys23), the FR3 cysteine that anchors CDR-H3 (IMGT Cys104),
    and a canonical ``WGQGTQVTVSS`` FR4 -- with a made-up CDR-H3 that spells
    ``SYNTHETIC``, so the loop that comes back says what it is.  It is synthetic for a
    licensing reason: the anti-TfR1 VHH this package was developed against is claimed
    subject matter of US 12,152,317 B2, and ``maskmarginal`` ships under MIT, which
    would purport to grant rights over any sequence inlined in it.  **Do not replace
    this example with a real or published sequence.**

    >>> r = extract_cdr3("QVQLQESGGGLVQAGGSLRLSCAASGRPFTVNRMGWYRQAPGKEREFVAAIRWHGGQTD"
    ...                  "YADSVKGRFTISRDNAKNQVYLQMNSIKPEDTAVYYCSYNTHETICWGQGTQVTVSS",
    ...                  method="regex")
    >>> r.loop
    'SYNTHETIC'
    >>> r.definition
    'IMGT CDR3, positions 105-117 (approximated by the C104/W118 motif anchors; definition exact by construction, anchor-finder heuristic)'
    """
    if on_failure not in ("raise", "flag", "drop"):
        raise ValueError(
            f"on_failure must be 'raise', 'flag' or 'drop', got {on_failure!r}"
        )
    if method not in ("auto", "riot_na", "regex"):
        raise ValueError(
            f"method must be 'auto', 'riot_na' or 'regex', got {method!r}"
        )

    if method == "regex":
        res = _extract_regex(
            sequence,
            relaxed_anchor=relaxed_anchor,
            max_loop=max_loop,
            min_domain_len=min_domain_len,
        )
    elif method == "riot_na":
        _get_riot()  # raises NumberingUnavailableError if absent
        res = _extract_riot(sequence, scheme, header)
    else:  # auto
        if riot_na_available():
            res = _extract_riot(sequence, scheme, header)
            if report_disagreement:
                alt = _extract_regex(
                    sequence,
                    relaxed_anchor=relaxed_anchor,
                    max_loop=max_loop,
                    min_domain_len=min_domain_len,
                )
                res.extras["regex_loop"] = alt.loop
                res.extras["regex_reason"] = alt.reason
                res.extras["methods_agree"] = (
                    None if (alt.loop is None or res.loop is None) else alt.loop == res.loop
                )
                if res.extras["methods_agree"] is False:
                    res.reason = _join_reason(res.reason, "disagrees_with_regex")
                elif not res.ok and not alt.ok and alt.reason:
                    # Both tiers refused.  The regex's reason is usually the more
                    # specific one ("too_short_for_v_domain:7<60" against
                    # "riot_na_no_cdr3"), so carry it into the reason the census counts
                    # rather than leaving it only in extras.
                    res.reason = _join_reason(res.reason, f"regex:{alt.reason}")
        else:
            res = _extract_regex(
                sequence,
                relaxed_anchor=relaxed_anchor,
                max_loop=max_loop,
                min_domain_len=min_domain_len,
            )
            res.extras["riot_na_available"] = False

    if not res.ok and on_failure == "raise":
        raise CDR3ExtractionError(sequence, res.reason or "unknown")
    return res


def _join_reason(a: str | None, b: str) -> str:
    return b if not a else f"{a};{b}"


def extract_cdr3_batch(
    sequences: Iterable[str],
    *,
    on_failure: str = "flag",
    **kwargs: Any,
) -> list[CDR3Result]:
    """Extract from many sequences.

    With ``on_failure="drop"`` the failures are omitted from the returned list -- which
    is exactly the operation that produced the study's silent, label-correlated
    attrition.  Pass the same sequences to :func:`attrition_census` before you trust a
    dropped set.
    """
    out = []
    for s in sequences:
        r = extract_cdr3(s, on_failure="raise" if on_failure == "raise" else "flag", **kwargs)
        if on_failure == "drop" and not r.ok:
            continue
        out.append(r)
    return out


# -- the census ---------------------------------------------------------------


def attrition_census(
    sequences: Sequence[str],
    labels: Sequence[Any] | None = None,
    *,
    results: Sequence[CDR3Result] | None = None,
    **kwargs: Any,
) -> dict:
    """Report who survived CDR-H3 extraction, and -- given labels -- whether that was fair.

    This is the function the study needed and did not have.  Its own label-correlated
    attrition (binders accepted at 86.31%, non-binders at 89.00%, chi-squared
    p = 1.19e-07) was found only because somebody thought to look.  Here looking is the
    default: the census is cheap, and a filter you have not measured is a filter you do
    not understand.

    Parameters
    ----------
    labels:
        Optional per-sequence class label.  When given, the census adds the
        **class-conditional accept rate** and a chi-squared test of independence between
        class and acceptance.  A small p means your filter moved the class balance.
    results:
        Pre-computed results, to avoid extracting twice.

    Returns
    -------
    A dict with ``n_in``, ``n_out``, ``accept_rate``, ``reasons`` (a reason -> count
    mapping, descending), ``confidence`` counts, ``methods`` counts, ``length`` summary,
    and -- with labels -- ``by_label`` and ``chi2``.

    Notes
    -----
    The chi-squared test needs at least two classes and a non-degenerate 2xN table.  When
    it cannot be computed the ``chi2`` entry records *why* rather than omitting itself,
    so a caller cannot mistake "not computed" for "not significant".
    """
    if results is None:
        results = [extract_cdr3(s, on_failure="flag", **kwargs) for s in sequences]
    if len(results) != len(sequences):
        raise ValueError(
            f"results has {len(results)} entries for {len(sequences)} sequences"
        )

    ok = [r.ok for r in results]
    n_in, n_out = len(results), int(sum(ok))
    reasons = Counter(r.reason for r in results if not r.ok)
    caveats = Counter(r.reason for r in results if r.ok and r.reason)
    lengths = [len(r) for r in results if r.ok]

    census: dict = {
        "n_in": n_in,
        "n_out": n_out,
        "n_refused": n_in - n_out,
        "accept_rate": (n_out / n_in) if n_in else float("nan"),
        "reasons": dict(reasons.most_common()),
        "caveats_on_accepted": dict(caveats.most_common()),
        "confidence": dict(Counter(r.confidence for r in results).most_common()),
        "methods": dict(Counter(r.method for r in results).most_common()),
        "length": (
            {
                "min": min(lengths),
                "max": max(lengths),
                "mean": sum(lengths) / len(lengths),
            }
            if lengths
            else None
        ),
    }

    disagree = [
        r for r in results if r.extras.get("methods_agree") is False
    ]
    if any("methods_agree" in r.extras for r in results):
        comparable = [r for r in results if r.extras.get("methods_agree") is not None]
        census["method_disagreement"] = {
            "n_comparable": len(comparable),
            "n_disagree": len(disagree),
            "rate": (len(disagree) / len(comparable)) if comparable else float("nan"),
            "examples": [
                {"loop": r.loop, "regex_loop": r.extras.get("regex_loop")}
                for r in disagree[:10]
            ],
        }

    if labels is not None:
        if len(labels) != len(sequences):
            raise ValueError(
                f"labels has {len(labels)} entries for {len(sequences)} sequences"
            )
        by_label: dict = {}
        for lab in sorted(set(labels), key=repr):
            idx = [i for i, l in enumerate(labels) if l == lab]
            k = int(sum(ok[i] for i in idx))
            by_label[str(lab)] = {
                "n": len(idx),
                "n_accepted": k,
                "accept_rate": k / len(idx) if idx else float("nan"),
            }
        census["by_label"] = by_label
        census["chi2"] = _chi2_accept(labels, ok)
    return census


def _chi2_accept(labels: Sequence[Any], ok: Sequence[bool]) -> dict:
    """Chi-squared test of independence between class label and acceptance."""
    classes = sorted(set(labels), key=repr)
    if len(classes) < 2:
        return {"computed": False, "why": "only one class present"}
    table = [
        [
            sum(1 for l, o in zip(labels, ok) if l == c and o),
            sum(1 for l, o in zip(labels, ok) if l == c and not o),
        ]
        for c in classes
    ]
    if any(sum(row) == 0 for row in table) or all(row[1] == 0 for row in table):
        return {"computed": False, "why": "degenerate contingency table"}
    try:
        from scipy.stats import chi2_contingency

        stat, p, dof, _ = chi2_contingency(table)
    except Exception as exc:  # pragma: no cover
        return {"computed": False, "why": f"{type(exc).__name__}: {exc}"}
    return {
        "computed": True,
        "statistic": float(stat),
        "p": float(p),
        "dof": int(dof),
        "table": table,
        "classes": [str(c) for c in classes],
        "note": (
            "A small p means CDR-H3 extraction accepted the classes at different rates, "
            "so any set filtered by it has a different class balance than the input."
        ),
    }
