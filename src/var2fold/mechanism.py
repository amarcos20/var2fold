"""Which mechanism do the scores point to: the protein, splicing, both or neither?

Two separate lines of evidence, each with one threshold:

* **protein**: AlphaMissense at or above its authors' "likely pathogenic" cut-off
  (0.564, Cheng et al. 2023);
* **splicing**: |AlphaGenome splicing effect| above the 95th percentile of the
  benign variants in the ClinVar benchmark (`notebooks/clinvar_benchmark.ipynb`),
  which also checks the rule with that threshold refitted without each gene.

The result is a hypothesis to test (e.g. with a minigene assay), not a
classification. "none" means neither score is high, not that a variant is benign.
The splicing threshold was measured on missense variants, in transverse colon
with a 1 Mb window; with other settings treat it as indicative.
"""

from __future__ import annotations

import math

AM_THRESHOLD = 0.564
SPLICING_THRESHOLD = 0.483
MECHANISMS = ("protein", "splicing", "both", "none")


def _known(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


def mechanism_hypothesis(
    am_pathogenicity: float | None,
    splicing: float | None,
    *,
    am_threshold: float = AM_THRESHOLD,
    splicing_threshold: float = SPLICING_THRESHOLD,
) -> str | None:
    """One of `MECHANISMS`, or None when the available scores cannot tell.

    "none" needs both scores: a low splicing score says nothing about the protein
    when AlphaMissense has no prediction (and the reverse).
    """
    protein = am_pathogenicity >= am_threshold if _known(am_pathogenicity) else None
    splice = abs(splicing) > splicing_threshold if _known(splicing) else None
    if protein and splice:
        return "both"
    if protein:
        return "protein"
    if splice:
        return "splicing"
    return None if protein is None or splice is None else "none"
