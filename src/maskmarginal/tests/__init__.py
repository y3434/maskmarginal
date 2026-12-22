"""Tests for :mod:`maskmarginal`, in five tiers.

* **Tier 0** -- source-level extraction proof.  Lifts each function's source straight out
  of the study's notebook generator, execs it, and asserts bitwise equality against the
  library version *in the same process*.
* **Tier 1** -- golden statistics from the study's converged run.
* **Tier 2** -- golden identity and clustering.
* **Tier 3** -- golden scorer: real forward passes against the study's arm-A block.
* **Tier 4** -- property tests, no fixtures, always runnable.

Tiers 0-3 need fixtures that are **not vendored into this package** and never will be;
see ``conftest.py``.  They skip with an explicit reason when the fixtures are absent.
Run with ``--strict-fixtures`` to turn every such skip into a failure.
"""
