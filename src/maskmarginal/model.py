"""Model and tokenizer plumbing for masked-marginal scoring.

This module exists to turn the originating study's *module-level globals* into
*parameters*.  In the study's notebook, ``tok``, ``SPECIAL``, ``DEV``, ``SPACED``,
``AA_ID`` and ``CFG["max_len"]`` were globals that the scoring functions closed over.
That is fine in a notebook, which is one process scoring one model.  It is not fine in
a library, where two scorers with two tokenizers must be able to coexist.

Nothing here names any particular checkpoint.  The harness takes *any* HuggingFace
masked-LM plus its tokenizer, provided the tokenizer emits exactly one token per
residue; that contract is checked, not assumed.

``transformers`` and ``torch`` are imported lazily, inside the functions that need
them, so that ``import maskmarginal`` works in an environment that has neither (the
identity, statistics and CDR-H3 code does not need a model).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .errors import TokenizerContractError, TruncatedSequenceError, UnknownResidueError

__all__ = [
    "TokenizerSpec",
    "MaskedLMScorer",
    "probe_spaced",
    "describe_tokenizer",
    "residue_token_ids",
]

#: The probe the study used to decide the tokenizer's input format.
#: ``scripts/make_notebook_13.py:996`` -- ``probe = "QVQLVESGGG"``.
DEFAULT_PROBE = "QVQLVESGGG"


def probe_spaced(tokenizer: Any, probe: str = DEFAULT_PROBE) -> bool:
    """Detect whether *tokenizer* wants residues space-separated.

    Reproduces ``scripts/make_notebook_13.py:997-999`` exactly: tokenize the probe
    raw and space-joined, and pick whichever token count lands closer to
    ``len(probe) + 2`` (one token per residue, plus two special tokens).

    Returns ``True`` for a space-separated vocabulary (ESM-2, ProtBert style),
    ``False`` for a raw one (nanoBERT style).

    This is a heuristic, not a guarantee.  It is only ever a *suggestion* for
    :class:`TokenizerSpec`, whose constructor then verifies the round trip and
    raises :class:`~maskmarginal.errors.TokenizerContractError` if the guess was
    wrong.  A tie goes to raw, because ``<`` is strict -- same as the study.
    """
    n_raw = len(tokenizer(probe)["input_ids"])
    n_spaced = len(tokenizer(" ".join(probe))["input_ids"])
    target = len(probe) + 2
    return abs(n_spaced - target) < abs(n_raw - target)


@dataclass(frozen=True)
class TokenizerSpec:
    """Everything the scorer needs to know about a tokenizer, resolved once.

    Parameters
    ----------
    tokenizer:
        A HuggingFace tokenizer.  Must emit exactly one token per residue.
    max_len:
        **Required, deliberately no default.**  A default here would silently
        truncate somebody else's protein.  Truncation is the one failure mode of this
        harness that produces a wrong number rather than an error, so the caller must
        state the limit and own it.  See
        :class:`~maskmarginal.errors.TruncatedSequenceError`.
    spaced:
        Whether to space-join residues before tokenizing.  ``None`` (the default)
        runs :func:`probe_spaced` to decide.
    probe:
        The sequence used to check the one-token-per-residue contract.

    Attributes
    ----------
    special_ids:
        ``frozenset`` of the tokenizer's special-token ids.  The study kept this as the
        global ``SPECIAL`` (``make_notebook_13.py:1000``); masked-marginal scoring
        needs it to find the residue positions, and ``mask_batch`` needs it to avoid
        corrupting them.
    """

    tokenizer: Any
    max_len: int
    spaced: bool = field(default=None)  # type: ignore[assignment]
    probe: str = DEFAULT_PROBE
    special_ids: frozenset = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.max_len, int) or self.max_len <= 0:
            raise ValueError(
                f"max_len must be a positive int, got {self.max_len!r}. There is no "
                f"default on purpose: a default silently truncates."
            )
        if self.spaced is None:
            object.__setattr__(self, "spaced", probe_spaced(self.tokenizer, self.probe))
        object.__setattr__(
            self, "special_ids", frozenset(self.tokenizer.all_special_ids)
        )
        self._check_round_trip()

    def _check_round_trip(self) -> None:
        got = len(self.encode(self.probe)["input_ids"][0])
        want = len(self.probe) + 2
        if got != want:
            raise TokenizerContractError(
                f"tokenizer round-trip failed: probe {self.probe!r} "
                f"({len(self.probe)} residues) produced {got} tokens, expected {want} "
                f"(one per residue + 2 specials) with spaced={self.spaced}. "
                f"Masked-marginal scoring is only defined for a one-token-per-residue "
                f"vocabulary; a sub-word tokenizer cannot be used."
            )

    # -- encoding -------------------------------------------------------------

    def text(self, sequence: str) -> str:
        """The string actually handed to the tokenizer."""
        return " ".join(sequence) if self.spaced else sequence

    def encode(self, sequence: str, max_len: int | None = None) -> Mapping[str, Any]:
        """Tokenize one sequence to ``return_tensors="pt"``.

        Reproduces ``make_notebook_13.py:1008-1011`` (``encode``) with ``tok``,
        ``SPACED`` and ``CFG["max_len"]`` taken from ``self`` instead of from module
        globals.  ``truncation=True`` is kept so the behaviour matches, which is
        exactly why callers must never trust the result without the length check that
        :meth:`residue_positions` performs.
        """
        return self.tokenizer(
            self.text(sequence),
            return_tensors="pt",
            truncation=True,
            max_length=max_len if max_len is not None else self.max_len,
        )

    def encode_batch(self, sequences: Sequence[str], max_len: int | None = None):
        """Tokenize many sequences with padding, as the study's ``make_batches`` did."""
        return self.tokenizer(
            [self.text(s) for s in sequences],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len if max_len is not None else self.max_len,
        )

    def residue_positions(self, sequence: str, label: str | None = None) -> tuple[Any, list[int]]:
        """Return ``(input_ids, residue_index)`` or raise if the sequence truncated.

        ``residue_index`` lists the positions in ``input_ids`` that hold residues --
        i.e. the positions a masked marginal is defined at.  The study computed the
        same list at ``make_notebook_13.py:1125-1126`` and then returned
        ``(None, None)`` when ``len(idx) != len(seq)``; the caller's ``assert`` turned
        that into an error.  Here it is the error, directly.
        """
        ids = self.encode(sequence)["input_ids"][0]
        idx = [i for i, t in enumerate(ids.tolist()) if t not in self.special_ids]
        if len(idx) != len(sequence):
            raise TruncatedSequenceError(
                n_residues=len(sequence),
                n_scorable=len(idx),
                max_len=self.max_len,
                label=label,
            )
        return ids, idx

    @property
    def mask_token_id(self) -> int:
        return self.tokenizer.mask_token_id

    def __len__(self) -> int:
        return len(self.tokenizer)


def describe_tokenizer(spec_or_tokenizer: Any, probe: str = DEFAULT_PROBE) -> dict:
    """Summarise a tokenizer's relevant properties, for a run-config record.

    Accepts either a :class:`TokenizerSpec` or a bare tokenizer.  Returns plain JSON-
    serialisable types so it can be written straight into a run config next to the
    numbers it explains.
    """
    if isinstance(spec_or_tokenizer, TokenizerSpec):
        spec = spec_or_tokenizer
        tok = spec.tokenizer
        spaced, max_len = spec.spaced, spec.max_len
        special = sorted(spec.special_ids)
    else:
        tok = spec_or_tokenizer
        spaced, max_len = probe_spaced(tok, probe), None
        special = sorted(tok.all_special_ids)
    return {
        "tokenizer_class": type(tok).__name__,
        "vocab_size": len(tok),
        "spaced_tokenizer": bool(spaced),
        "max_len": max_len,
        "special_ids": special,
        "mask_token_id": tok.mask_token_id,
        "unk_token_id": tok.unk_token_id,
        "probe": probe,
        "n_tokens_raw": len(tok(probe)["input_ids"]),
        "n_tokens_spaced": len(tok(" ".join(probe))["input_ids"]),
    }


def residue_token_ids(tokenizer: Any, residues: Sequence[str]) -> dict:
    """Map each residue letter to its single token id, refusing any that is not one.

    Reproduces ``make_notebook_13.py:1043-1048``: the study built ``AA_ID`` this way
    and asserted no residue mapped to ``unk``.  The single-position marginal is a
    difference of two rows of a log-softmax indexed by these ids, so a residue that
    tokenizes to ``unk`` would quietly make that difference meaningless.
    """
    unk = tokenizer.unk_token_id
    out = {a: tokenizer.convert_tokens_to_ids(a) for a in sorted(set(residues))}
    bad = [a for a, i in out.items() if i is None or i == unk]
    if bad:
        raise UnknownResidueError(
            f"residues {bad} are not single tokens in this vocabulary "
            f"(they map to unk_token_id={unk}). The single-position marginal indexes "
            f"a log-softmax row by these ids and would be meaningless for them."
        )
    return out


class MaskedLMScorer:
    """A masked-LM and its tokenizer, bound together with the settings scoring needs.

    This is the study's scoring context made explicit.  It owns what were globals:
    the tokenizer (``tok``), the special ids (``SPECIAL``), the input format
    (``SPACED``), the device (``DEV``), the length limit (``CFG["max_len"]``), the
    scoring batch size, and the residue token ids (``AA_ID``).

    **It computes pseudo-log-likelihoods.  It does not predict binding.**  See the
    package docstring.

    Parameters
    ----------
    model:
        Any ``AutoModelForMaskedLM``-like object.  A PEFT-wrapped model works; note
        that PEFT proxies ``.config`` through to its base model, which is why nothing
        here reads ``model.config.vocab_size`` (see
        :func:`maskmarginal.scoring.sequence_logprobs`).
    tokenizer_spec:
        A :class:`TokenizerSpec`, or a bare tokenizer together with ``max_len``.
    max_len:
        Only used when ``tokenizer_spec`` is a bare tokenizer.  Required in that case.
    device:
        Where to run the forward passes.  ``None`` leaves the model where it is and
        infers the device from its first parameter.
    batch_size:
        How many masked copies of one sequence to push through at once.  Purely a
        throughput knob: the study used 256, large enough that a single sequence is
        one forward pass.  It does not change the result.
    residues:
        Residue alphabet to resolve token ids for.  ``None`` uses the 20 standard
        amino acids.
    """

    #: The 20 standard amino acids, used when ``residues`` is not given.
    STANDARD_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"

    def __init__(
        self,
        model: Any,
        tokenizer_spec: Any,
        *,
        max_len: int | None = None,
        device: Any = None,
        batch_size: int = 256,
        residues: Sequence[str] | None = None,
    ):
        if isinstance(tokenizer_spec, TokenizerSpec):
            if max_len is not None and max_len != tokenizer_spec.max_len:
                raise ValueError(
                    f"max_len={max_len} contradicts the TokenizerSpec's "
                    f"max_len={tokenizer_spec.max_len}; pass it in one place only."
                )
            self.spec = tokenizer_spec
        else:
            if max_len is None:
                raise TypeError(
                    "max_len is required when tokenizer_spec is a bare tokenizer. "
                    "There is no default: a default silently truncates."
                )
            self.spec = TokenizerSpec(tokenizer_spec, max_len=max_len)

        self.model = model
        self.batch_size = int(batch_size)
        self.device = self._resolve_device(device)
        self.residue_ids = residue_token_ids(
            self.spec.tokenizer, residues if residues is not None else self.STANDARD_RESIDUES
        )

    def _resolve_device(self, device: Any) -> Any:
        import torch  # lazy: identity/stats/cdr3 do not need torch

        if device is None:
            try:
                return next(self.model.parameters()).device
            except (StopIteration, AttributeError):
                return torch.device("cpu")
        dev = torch.device(device) if isinstance(device, str) else device
        self.model.to(dev)
        return dev

    # -- convenience ----------------------------------------------------------

    @property
    def tokenizer(self) -> Any:
        return self.spec.tokenizer

    @property
    def max_len(self) -> int:
        return self.spec.max_len

    @property
    def special_ids(self) -> frozenset:
        return self.spec.special_ids

    @property
    def spaced(self) -> bool:
        return self.spec.spaced

    def eval(self) -> "MaskedLMScorer":
        """Put the model in eval mode and return self, so calls can be chained."""
        self.model.eval()
        return self

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        max_len: int,
        device: Any = None,
        batch_size: int = 256,
        residues: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> "MaskedLMScorer":
        """Load a HuggingFace masked-LM by id.  ``max_len`` is keyword-only and required.

        ``transformers`` is imported here, not at module scope, so that the rest of the
        package works without it.
        """
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, **kwargs)
        model = AutoModelForMaskedLM.from_pretrained(model_id, **kwargs)
        model.eval()
        return cls(
            model,
            TokenizerSpec(tok, max_len=max_len),
            device=device,
            batch_size=batch_size,
            residues=residues,
        )

    def describe(self) -> dict:
        """A run-config record for this scorer: what was loaded and how it is set up."""
        n_params = sum(p.numel() for p in self.model.parameters())
        out = {
            "n_params": int(n_params),
            "device": str(self.device),
            "batch_size": self.batch_size,
            "n_residue_ids": len(self.residue_ids),
        }
        out.update(describe_tokenizer(self.spec))
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            out["hidden_size"] = getattr(cfg, "hidden_size", None)
            out["num_hidden_layers"] = getattr(cfg, "num_hidden_layers", None)
        return out

    def __repr__(self) -> str:
        return (
            f"MaskedLMScorer(max_len={self.max_len}, spaced={self.spaced}, "
            f"device={self.device}, batch_size={self.batch_size})"
        )
