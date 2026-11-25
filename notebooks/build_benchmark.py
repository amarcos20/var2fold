"""Build and execute notebooks/clinvar_benchmark.ipynb (run from the repo root).

The variant set is examples/clinvar_missense_benchmark.vcf, written by
scripts/build_benchmark_set.py. AlphaGenome responses come from the local cache
once the set has been scored, so re-running costs no API quota.
"""

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

INTRO = """# Benchmark: do var2fold's scores separate pathogenic from benign variants?

A tool that links variants to regulation and structure is only useful if those signals carry information. This notebook tests that against ClinVar's expert classifications.

**Data.** [`examples/clinvar_missense_benchmark.vcf`](../examples/clinvar_missense_benchmark.vcf): 300 missense variants in six clinically actionable genes (BRCA1, BRCA2, TP53, MSH2, MLH1, PTEN), 25 Pathogenic/Likely pathogenic and 25 Benign/Likely benign per gene, chosen by ClinVar review status (most are *reviewed by expert panel*, i.e. ClinGen VCEP calls). The file is fixed and dated, so the benchmark does not drift as ClinVar updates.

**Features.** For each variant the full pipeline gives:

| Feature | Source | Expected direction |
|---|---|---|
| pLDDT at the mutated residue | AlphaFold DB | higher (ordered region) → pathogenic |
| \\|splicing effect\\| | AlphaGenome | larger → pathogenic |
| \\|expression effect\\| (RNA-seq gene LFC) | AlphaGenome | larger → pathogenic |
| \\|accessibility effect\\| (DNase/ATAC) | AlphaGenome | larger → pathogenic |
| AlphaMissense pathogenicity | Cheng et al. 2023, via Ensembl VEP | higher → pathogenic (**dedicated predictor, for comparison**) |
| gnomAD allele frequency | Ensembl VEP | lower → pathogenic (**reference only**) |

**Metric.** ROC AUC (0.5 = chance, 1 = perfect), with a 95% bootstrap CI and a Mann-Whitney p-value. AlphaGenome scores use a 1 Mb window in transverse colon tissue.

> **Circularity.** ClinVar classifiers use population frequency (ACMG criteria BA1/BS1/PM2), so gnomAD's AUC is inflated by construction and is shown only as a ceiling. They may also use computational predictors (PP3/BP4); neither AlphaFold pLDDT nor AlphaGenome is among the standard ones. AlphaMissense is not free of this either: it was trained with weak labels from population frequency, and its class cut-offs were calibrated on ClinVar, so its numbers here are probably optimistic."""

SETUP = """import logging
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from var2fold.config import Settings
from var2fold.mechanism import AM_THRESHOLD, SPLICING_THRESHOLD
from var2fold.pipeline import GenomeToStructurePipeline, batch_table
from var2fold.plots import style
from var2fold.validation import (
    DEFAULT_FEATURES,
    Feature,
    auc_by_group,
    evaluate_features,
    held_out_thresholds,
    matched_threshold,
    oriented,
    paired_auc_difference,
    roc_auc,
    roc_points,
    rule_performance,
    vcf_clinvar_labels,
)

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore", message="IProgress not found")
pd.set_option("display.width", 160)
pd.set_option("display.precision", 3)

ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
os.chdir(ROOT)  # .env, .cache/ and data/ are resolved from the project root
VCF = ROOT / "examples" / "clinvar_missense_benchmark.vcf"
COLON = "UBERON:0001157"  # transverse colon
FIG_DIR = ROOT / "docs" / "img"

pipeline = GenomeToStructurePipeline(Settings.from_env(), sequence_length=1_048_576)"""

RUN = """results = pipeline.run_vcf(VCF, conditions=[COLON], max_variants=None)
labels = vcf_clinvar_labels(VCF)
table = batch_table(results).drop(columns=["vcf_id"]).merge(labels, on="variant", how="inner")
failed = table["warnings"].fillna("").str.contains("failed")
table = table[~failed & table["label"].notna()].copy()
table["label"] = table["label"].astype(int)
table["class"] = table["label"].map({1: "pathogenic", 0: "benign"})
print(f"{len(table)} of {len(labels)} variants scored ({int(failed.sum())} failed)")
pd.crosstab(table["gene"], table["class"], margins=True)"""

REVIEW = """pd.crosstab(table["review_status"], table["class"])"""

OVERALL = """summary = evaluate_features(table, DEFAULT_FEATURES, n_boot=2000, seed=0)
summary"""

ROC = """fig, ax = plt.subplots(figsize=(5.6, 5.2))
colors = {"am_pathogenicity": "#ea580c",
          "residue_plddt": "#2563eb", "splicing": "#dc2626", "rna_lfc": "#16a34a",
          "accessibility": "#9333ea", "gnomad_af": "#9ca3af"}
names = {"am_pathogenicity": "AlphaMissense",
         "residue_plddt": "AlphaFold pLDDT", "splicing": "AlphaGenome |splicing|",
         "rna_lfc": "AlphaGenome |expression|", "accessibility": "AlphaGenome |accessibility|",
         "gnomad_af": "gnomAD AF (circular)"}
for f in DEFAULT_FEATURES:
    s = oriented(f, table)
    keep = s.notna()
    fpr, tpr = roc_points(s[keep], table.loc[keep, "label"])
    auc = summary.set_index("feature").loc[f.column, "auc"]
    ax.plot(fpr, tpr, color=colors[f.column], lw=2 if f.column != "gnomad_af" else 1.2,
            ls="-" if f.column != "gnomad_af" else "--", label=f"{names[f.column]}  AUC {auc:.2f}")
ax.plot([0, 1], [0, 1], color="#d1d5db", lw=1, ls=":")
ax.set_xlabel("False positive rate (benign called pathogenic)")
ax.set_ylabel("True positive rate (pathogenic detected)")
ax.set_title(f"ClinVar missense benchmark (n = {len(table)})", loc="left", fontsize=11)
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.set_aspect("equal")
style(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "benchmark_roc.png", dpi=150)
plt.show()"""

BY_GENE = """per_gene = auc_by_group(table, "gene", DEFAULT_FEATURES)
per_gene.style.format("{:.2f}").background_gradient(cmap="RdBu_r", vmin=0, vmax=1)"""

PLDDT = """fig, ax = plt.subplots(figsize=(8, 3.4))
# BRCA2 has no AlphaFold DB model, so it has no pLDDT column here
genes = sorted(table.dropna(subset=["residue_plddt"])["gene"].unique())
rng = np.random.default_rng(0)
for i, gene in enumerate(genes):
    for cls, dx, color in (("benign", -0.18, "#9ca3af"), ("pathogenic", 0.18, "#dc2626")):
        v = table.loc[(table["gene"] == gene) & (table["class"] == cls), "residue_plddt"].dropna()
        ax.scatter(i + dx + rng.uniform(-0.07, 0.07, len(v)), v, s=12, color=color, alpha=0.75,
                   label=cls if i == 0 else None, linewidths=0)
        ax.hlines(v.median(), i + dx - 0.12, i + dx + 0.12, color="black", lw=1.5)
ax.axhline(70, color="#d1d5db", lw=1, ls=":")
ax.set_xticks(range(len(genes)), genes)
ax.set_ylabel("pLDDT at the mutated residue")
ax.set_ylim(15, 102)
ax.legend(frameon=False, fontsize=8, loc="lower left")
style(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "benchmark_plddt.png", dpi=150)
plt.show()"""

BANDS = """bands = pd.cut(table["residue_plddt"], [0, 50, 70, 90, 100],
               labels=["<50 (disordered)", "50-70", "70-90", ">90 (very high)"])
pd.crosstab(bands, table["class"], margins=True).assign(
    pathogenic_share=lambda d: (d["pathogenic"] / d["All"]).round(2)
)"""

SPLICE = """cols = ["gene", "vcf_id", "class", "consequence", "splicing", "residue_plddt", "clnsig"]
table.assign(abs_splicing=table["splicing"].abs()).nlargest(12, "abs_splicing")[cols]"""

TOP_K = """abs_spl = table["splicing"].abs()
ranked = table.assign(abs_splicing=abs_spl).sort_values("abs_splicing", ascending=False)
pd.DataFrame(
    {"top_k": k, "pathogenic": int(ranked["label"].head(k).sum())} for k in (10, 20, 30, 50)
).assign(share=lambda d: (d["pathogenic"] / d["top_k"]).round(2))"""

SPLICE_TERMS = """splice_term = table["consequence"].fillna("").str.contains("splice")
print(pd.crosstab(splice_term.rename("VEP splice term"), table["class"]))
rest = ~splice_term
print(f"\\nAUC of |splicing| without VEP splice-region/donor variants: "
      f"{roc_auc(abs_spl[rest], table.loc[rest, 'label']):.2f} (n = {int(rest.sum())})")"""

COMPLEMENT = """threshold = abs_spl[table["label"] == 0].quantile(0.95)
high_splice = abs_spl > threshold
structure_miss = table["residue_plddt"].isna() | (table["residue_plddt"] < 70)
pathogenic = table["label"] == 1
print(f"|splicing| above the 95th percentile of benign variants ({threshold:.2f}):")
print(f"  benign      {int((~pathogenic & high_splice).sum()):3d} of {int((~pathogenic).sum())}")
print(f"  pathogenic  {int((pathogenic & high_splice).sum()):3d} of {int(pathogenic.sum())}")
print(f"  pathogenic with pLDDT < 70 or no model: "
      f"{int((pathogenic & structure_miss & high_splice).sum())} of "
      f"{int((pathogenic & structure_miss).sum())}")"""

MISSING = """missing = table[table["residue_plddt"].isna()]
missing.groupby(["gene", "class", "consequence"]).size().rename("variants").to_frame()"""

PAIRED = """plddt, am = Feature("residue_plddt", ""), Feature("am_pathogenicity", "")
pd.Series(paired_auc_difference(table, am, plddt, n_boot=2000, seed=0)).to_frame(
    "AlphaMissense (a) vs pLDDT (b)")"""

AM_MISSED = """am_score = table["am_pathogenicity"]
am_hit = (am_score >= AM_THRESHOLD).fillna(False)
missed = table[~am_hit].assign(abs_splicing=abs_spl)
print(f"Splicing threshold in var2fold.mechanism: {SPLICING_THRESHOLD}; "
      f"95th percentile of benign here: {abs_spl[table['label'] == 0].quantile(0.95):.3f}")
print(f"Pathogenic variants AlphaMissense misses or cannot score: {int(missed['label'].sum())} "
      f"(no score: {int((missed['label'] == 1)[missed['am_pathogenicity'].isna()].sum())})")
low = missed.dropna(subset=["am_pathogenicity"])
print(f"Among variants with AlphaMissense < {AM_THRESHOLD}: AUC of |splicing| "
      f"{roc_auc(low['abs_splicing'], low['label']):.2f}, of AlphaMissense itself "
      f"{roc_auc(low['am_pathogenicity'], low['label']):.2f} "
      f"({int(low['label'].sum())} pathogenic, {int((low['label'] == 0).sum())} benign)")
missed[missed["label"] == 1].sort_values("abs_splicing", ascending=False)[
    ["gene", "vcf_id", "consequence", "am_pathogenicity", "splicing", "residue_plddt"]]"""

RULES = """am0 = am_score.fillna(0)  # no score: never flagged by AlphaMissense
held_out = abs_spl > held_out_thresholds(abs_spl, table["label"], table["gene"])
combined = am_hit | held_out
budget = int((combined & (table["label"] == 0)).sum())
lower_cut = matched_threshold(am0, table["label"], budget)
rules = {
    f"AlphaMissense >= {AM_THRESHOLD}": am_hit,
    "VEP splice term": splice_term,
    "|splicing| (held-out threshold)": held_out,
    "AlphaMissense or VEP splice term": am_hit | splice_term,
    "AlphaMissense or |splicing| (held-out)": combined,
    f"AlphaMissense > {lower_cut:.3f} (same false positives)": am0 > lower_cut,
}
rule_performance(rules, table["label"], reference=f"AlphaMissense >= {AM_THRESHOLD}")"""

RULES_BY_GENE = """rows = []
for gene, sub in table.groupby("gene"):
    for cls, label in (("pathogenic", 1), ("benign", 0)):
        idx = sub.index[sub["label"] == label]
        rows.append({"gene": gene, "class": cls, "AlphaMissense": int(am_hit[idx].sum()),
                     "AlphaMissense or splicing": int(combined[idx].sum()), "of": len(idx)})
pd.DataFrame(rows).pivot(index="gene", columns="class",
                         values=["AlphaMissense", "AlphaMissense or splicing"])"""

MECHANISM = """pd.crosstab(table["mechanism"].fillna("not enough scores"), table["class"])"""

CONCLUSIONS = """## Conclusions

**Structure separates the classes well.** AlphaFold pLDDT at the mutated residue gives an AUC of **0.82** (95% CI 0.77–0.87; n = 233 with a model). 72% of variants at residues with pLDDT > 90 are pathogenic, against 7% below 50: pathogenic missense variants concentrate in the folded domains, benign ones in disordered linkers. The signal holds within every gene with a model (AUC 0.69 in MLH1 to 0.89 in BRCA1).

**Splicing is weaker on average but very specific at the top.** AlphaGenome's |splicing effect| has an AUC of **0.67** (0.61–0.73), but its largest scores are almost all pathogenic: **10 of the top 10 and 19 of the top 20**. Many sit on the last bases of an exon (VEP *splice_region* / *splice_donor*), such as BRCA1 D1692H, E1559K and D1778N, which ClinVar lists as missense. The signal is not only those: without VEP splice terms the AUC is still 0.64.

**The two signals are complementary.** Of the 31 pathogenic variants that structure cannot explain (pLDDT < 70 or no model), 10 have a splicing score above the 95th percentile of benign variants. These are candidates for a splicing mechanism and the clearest case for linking regulation and structure in one tool. A naive average of the two ranks does not raise the overall AUC, because splicing carries information only in its tail.

**AlphaMissense is the better classifier, as expected of a dedicated predictor.** Its AUC is **0.95** (0.92–0.97; n = 279 scored). On the 229 variants with both scores it beats pLDDT by 0.13 (paired 95% CI 0.07–0.19). var2fold does not compete with it; it now reports it.

**Splicing finds what AlphaMissense misses.** At its published cut-off (0.564) AlphaMissense misses 9 pathogenic variants and cannot score 3 more (two that VEP calls *splice_donor*, one *start_lost*). **10 of those 12 have a high AlphaGenome splicing score**, including BRCA1 E1559K and D1778N, TP53 S106R and MSH2 G669V. Where AlphaMissense says "not pathogenic", |splicing| separates the classes with AUC 0.95 (9 pathogenic, 112 benign).

**Flagging a variant when either score is high** detects 148 of 150 pathogenic variants, against 138 for AlphaMissense alone, and flags 29 benign variants instead of 20. With the splicing threshold set on the other genes only, lowering the AlphaMissense cut-off to the same 29 false positives reaches just 139. The gain over the free alternative is smaller: AlphaMissense plus VEP's splice terms detects 145 with 25 false positives. AlphaGenome's 3 extra pathogenic variants cost 4 more benign ones. All 23 variants with *both* signals are pathogenic.

**Expression and accessibility carry no signal here** (AUC 0.51 and 0.47, CIs spanning 0.5). This is the expected negative control: for coding missense variants, gene-level expression and local chromatin are not the mechanism.

### Caveats

* **gnomAD is circular** (AUC 0.89): ClinVar uses allele frequency to classify. It is a ceiling, not a competitor.
* **Partial circularity for splicing**: ClinGen expert panels may cite SpliceAI predictions (ACMG PP3/BP7), and AlphaGenome's splicing signal will correlate with SpliceAI's.
* **AlphaMissense has an easier job here than in practice**: its training used weak labels from population frequency and its cut-offs were calibrated on ClinVar, so overlap with these variants is likely. Its AUC is probably optimistic.
* **The combined rule rests on few variants**: 12 pathogenic variants missed by AlphaMissense, 10 rescued. The classes are balanced by design; at the low share of pathogenic variants in real sequencing data, the extra false positives weigh much more.
* **Missing structures are not random**: BRCA2 (3,418 aa) has no AlphaFold DB model served by the API, and 15 of the 25 PTEN benign "missense" variants lie in the N-terminal extension of the PTEN-L isoform, which is 5′ UTR in the canonical transcript. Both are excluded from the pLDDT AUC.
* **Selection**: variants are ranked by ClinVar review stars, not sampled at random, and benign variants come from fewer expert panels. 300 variants in 6 genes gives wide per-gene intervals.
* **Not a pathogenicity predictor.** pLDDT measures model confidence, not the effect of the substitution, and the mechanism column is a hypothesis, not a classification. Only AlphaMissense is compared here; REVEL and SpliceAI are the natural next comparisons."""

cells = [
    md(INTRO),
    code(SETUP),
    md(
        "## 1. Score the benchmark set\n\nOne call runs the whole pipeline; labels come from INFO/CLNSIG in the VCF."
    ),
    code(RUN),
    md("Review status of the selected variants (ClinVar stars):"),
    code(REVIEW),
    md("## 2. Overall discrimination"),
    code(OVERALL),
    code(ROC),
    md(
        "## 3. Per gene\n\nAUC of each feature within each gene (25 vs 25 variants, so each value has a wide CI, roughly ±0.15)."
    ),
    code(BY_GENE),
    md("## 4. Structure: where do pathogenic and benign variants sit on the AlphaFold model?"),
    code(PLDDT),
    code(BANDS),
    md("## 5. Splicing: the largest AlphaGenome splicing effects"),
    code(SPLICE),
    md("How many of the largest splicing scores are pathogenic?"),
    code(TOP_K),
    md("Is the splicing signal only the variants VEP already flags as splice-related?"),
    code(SPLICE_TERMS),
    md("## 6. Does splicing explain pathogenic variants that structure misses?"),
    code(COMPLEMENT),
    md("## 7. Which variants have no pLDDT?"),
    code(MISSING),
    md(
        "## 8. AlphaMissense: how much does a dedicated predictor add, and what does it miss?\n\nFirst, the AUC difference against pLDDT on the variants that have both scores (paired bootstrap)."
    ),
    code(PAIRED),
    md(
        "AlphaMissense scores the amino-acid change. A variant that acts through splicing should look harmless to it, which is where AlphaGenome could help:"
    ),
    code(AM_MISSED),
    md(
        "**Is it worth flagging a variant when either score is high?** A fair test needs three things: the splicing threshold for each gene is set on the benign variants of the *other* genes; the comparison is against simply lowering the AlphaMissense cut-off until it flags as many benign variants; and against the free alternative, VEP's own splice annotation."
    ),
    code(RULES),
    md("Flagged variants per gene (25 of each class):"),
    code(RULES_BY_GENE),
    md(
        "The `mechanism` column that var2fold reports (fixed thresholds, so slightly different from the held-out rule above):"
    ),
    code(MECHANISM),
    md(CONCLUSIONS),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path("notebooks/clinvar_benchmark.ipynb")
if "--no-exec" not in sys.argv:
    NotebookClient(
        nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}
    ).execute()
nbf.write(nb, out)
print("wrote", out)
