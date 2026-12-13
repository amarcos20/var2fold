# var2fold

[![CI](https://github.com/amarcos20/var2fold/actions/workflows/ci.yml/badge.svg)](https://github.com/amarcos20/var2fold/actions/workflows/ci.yml)

**From a genetic variant to its predicted regulatory effect to the 3D protein it hits, in one command.**

**[Live demo: interactive 3D viewers for BRCA1 and TP53, and the ClinVar benchmark](https://amarcos20.github.io/var2fold/)**

`var2fold` starts from a variant, a VCF, a region, or just a **gene symbol** (its known pathogenic variants are pulled from ClinVar), and links three data sources:

1. **Ensembl VEP / REST** finds the gene, the consequence, the protein position and the UniProt accession for a GRCh38 variant or region. It also returns the allele-specific ClinVar significance, rsID, gnomAD frequency and the [AlphaMissense](https://doi.org/10.1126/science.adg7492) score.
2. **[AlphaGenome](https://deepmind.google.com/science/alphagenome)** (Google DeepMind) scores the variant with the model's recommended variant scorers (expression, chromatin accessibility, histone marks, TF binding, methylation, splicing, 3D contacts) over up to 1 Mb of sequence context, using the AlphaGenome 2 SDK.
3. **[AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk)** (EMBL-EBI) supplies the predicted 3D structure, with per-residue pLDDT confidence at the mutated residue.

![3D viewer for TP53 R175H: AlphaFold model coloured by pLDDT, Arg175 highlighted, AlphaGenome effect scores alongside](docs/img/tp53_r175h_viewer.png)

## Does it work? A ClinVar benchmark

On **300 expert-reviewed missense variants** in six genes (BRCA1, BRCA2, TP53, MSH2, MLH1, PTEN; 150 pathogenic, 150 benign), each var2fold feature was scored against ClinVar's classification ([`notebooks/clinvar_benchmark.ipynb`](notebooks/clinvar_benchmark.ipynb)):

| Feature | ROC AUC (95% CI) | Reading |
|---|---|---|
| AlphaMissense (dedicated predictor, for comparison) | **0.95** (0.92–0.97) | the better classifier, as expected |
| AlphaFold pLDDT at the mutated residue | **0.82** (0.77–0.87) | pathogenic variants sit in folded domains |
| AlphaGenome \|splicing effect\| | **0.67** (0.61–0.73) | weak on average, but 19 of the top 20 scores are pathogenic |
| AlphaGenome \|expression effect\| | 0.51 (0.44–0.57) | no signal (expected for missense) |
| AlphaGenome \|accessibility effect\| | 0.47 (0.41–0.54) | no signal (expected for missense) |
| gnomAD allele frequency | 0.89 (0.86–0.93) | ceiling only: ClinVar uses it to classify |

![ROC curves on the ClinVar missense benchmark](docs/img/benchmark_roc.png)

Structure and regulation are **complementary**: of the 31 pathogenic variants that structure cannot explain (pLDDT < 70 or no model), AlphaGenome gives 10 a splicing score above the 95th percentile of benign variants. Many are "missense" variants on the last bases of an exon, such as BRCA1 D1692H and E1559K. 

**Splicing also finds what AlphaMissense misses.** AlphaMissense misses or cannot score 12 of the 150 pathogenic variants, and 10 of those have a high AlphaGenome splicing score. Flagging a variant when either score is high, with the splicing threshold set on the other genes only:

| Rule | Pathogenic detected (of 150) | Benign flagged (of 150) |
|---|---:|---:|
| AlphaMissense ≥ 0.564 (published cut-off) | 138 | 20 |
| AlphaMissense, cut-off lowered to 29 false positives | 139 | 29 |
| AlphaMissense or a VEP splice term | 145 | 25 |
| **AlphaMissense or AlphaGenome splicing** | **148** | 29 |

Most of the gain over AlphaMissense alone is already in VEP's splice annotation; AlphaGenome adds 3 pathogenic variants for 4 more benign ones. The numbers are small and the classes are balanced by design, so this is evidence of complementarity, not a recommended clinical rule.

The notebook covers per-gene results and the caveats (circularity, including AlphaMissense's, missing structures for BRCA2, the PTEN-L isoform, selection by review status). The variant set is fixed in [`examples/clinvar_missense_benchmark.vcf`](examples/clinvar_missense_benchmark.vcf) (built by `scripts/build_benchmark_set.py`); rebuild the notebook with `python notebooks/build_benchmark.py`.

## Architecture

A black-and-white diagram with the reason for every stage is in [`ARCHITECTURE.pdf`](ARCHITECTURE.pdf).

```mermaid
flowchart LR
    CLI["CLI<br/>pipeline.py"] --> P[GenomeToStructurePipeline]
    P --> GM["GeneMapper<br/>gene_mapping.py"]
    P --> AG["AlphaGenomeClient<br/>alphagenome_client.py"]
    P --> AF["AlphaFoldClient<br/>alphafold_client.py"]
    P --> CV["ClinVarClient<br/>clinvar.py"]
    CV -->|esearch / esummary| NCBI[(NCBI E-utilities)]

    GM -->|VEP / overlap| ENS[(Ensembl REST)]
    GM -->|accession · domains| UP[(UniProt REST)]
    AG -->|gRPC via SDK| AGAPI[(AlphaGenome API)]
    AG <-->|sha256-keyed JSON| CACHE[[.cache/alphagenome]]
    AF -->|/api/prediction| AFDB[(AlphaFold DB)]
    AF -->|PDB/mmCIF| FILES[[data/structures]]
    AF -->|Bio.PDB pLDDT| P
    P --> R["ReportWriter<br/>report.py · 3Dmol.js"]

    P --> OUT["results/*.json · *_scores.csv<br/>*.html 3D viewer"]
    P --> NB["plots.py<br/>gene_report.ipynb"]
```

| Module | Responsibility |
|---|---|
| `config.py` | Reads settings strictly from env vars (`.env` via python-dotenv). The API key is held as a `SecretStr`. |
| `models.py` | Pydantic models: `GenomicVariant`, `GenomicInterval`, `VariantAnnotation`, `VariantScores`/`ScorerSummary`, `TrackSummary`, `AlphaFoldEntry`, `ProteinFeature`, `PipelineResult` |
| `alphagenome_client.py` | Wraps the official SDK (`score_variant`, `predict_variant`, `predict_interval`), adds a content-addressed JSON cache and a throttle, summarises scores per scorer and compares conditions |
| `alphafold_client.py` | AlphaFold DB metadata, cached structure download, per-residue pLDDT parsing |
| `gene_mapping.py` | Variant/region → gene → UniProt, plus ClinVar, rsID, gnomAD AF and AlphaMissense (batched Ensembl VEP, Ensembl overlap, UniProt search) and UniProt domain architecture |
| `clinvar.py` | Gene symbol → known ClinVar variants (NCBI E-utilities): SPDI → VCF coordinates, ranking by review status with ties spread along the gene, VCF export |
| `mechanism.py` | Per-variant hypothesis (protein, splicing, both, none) from AlphaMissense and the AlphaGenome splicing effect |
| `vcf.py` | Dependency-free VCF reader (plain or gzip); splits multi-allelic records and skips symbolic ALTs |
| `http_session.py` | Shared `requests` session that retries 429/5xx and honours `Retry-After` |
| `report.py` | Self-contained HTML report: 3Dmol.js viewer coloured by pLDDT, mutated residue highlighted |
| `gene_viewer.py` | One HTML page per batch: every variant on the AlphaFold model, clickable table, provenance panel |
| `provenance.py` | Date, git commit, SDK, Ensembl release, AlphaFold model versions, parameters and data-source attribution |
| `validation.py` | Benchmark helpers: ClinVar labels, dependency-free ROC AUC with bootstrap CIs and Mann-Whitney p, per-gene AUC, paired AUC difference, held-out thresholds |
| `plots.py` | Notebook figures: pLDDT profile with variants and domains (collision-free labels), AlphaGenome effect panels |
| `pipeline.py` | Orchestration, batch summary and data-driven findings, reporting, and the CLI |

### Design notes

- **AlphaGenome has no public REST endpoint.** Access goes through the official `alphagenome` Python SDK (gRPC, `alphagenome.models.v2`). The SDK is an optional extra, imported lazily, so the structure and annotation features work without it.
- **Variant scores vs raw tracks:** the headline numbers come from `score_variant` with AlphaGenome's recommended scorers. These are the model's own recipes, e.g. a log2 ratio in a 501 bp window around the variant, or gene-level log fold change. The summary keeps the strongest score per (output type, scorer) and separates *effect* scorers (ALT vs REF) from *activity* scorers (max of REF/ALT). `--outputs` additionally summarises raw REF/ALT tracks.
- **Windows match the SDK:** `GenomicInterval.resized` reproduces `genome.Interval.resize` exactly. AlphaGenome is not perfectly shift-invariant, so a 1 bp offset in the window would change the scores.
- **Caching:** each AlphaGenome request is canonicalised (kind, variant or region, window, condition, outputs) and hashed with SHA-256. The reduced result is stored as JSON under `.cache/alphagenome/`. Repeated runs cost zero API quota. Pass `--no-cache` to force a live call.
- **Conditions:** AlphaGenome 2 predicts for one *condition*, built from at most one ontology term per type, e.g. `UBERON:0000178_CL:0001054` (blood, CD14+ monocytes). Repeat `-c/--condition` to compare several. Each condition is its own cached call, and the results are pivoted into one table with a column per biosample.
- **Mechanism hypothesis:** `protein` means AlphaMissense ≥ 0.564, `splicing` means an absolute splicing effect above 0.483 (the 95th percentile of benign benchmark variants), `both` and `none` follow. A missing score is never read as a low one: if the rest cannot tell, the value is empty. It is a hypothesis to test, not a classification.
- **Coordinates:** GRCh38 throughout. Variants are 1-based (VCF). Intervals are parsed from 1-based UCSC strings and stored 0-based half-open (BED/AlphaGenome).
- **Secrets:** the key is read only from `os.getenv("ALPHAGENOME_API_KEY")`. The placeholder value counts as unset, and the key is masked in every `repr`.

## Installation

As a command-line tool:

```bash
pip install "var2fold[alphagenome] @ git+https://github.com/amarcos20/var2fold"
export ALPHAGENOME_API_KEY=...    # or put it in a .env file in the working directory
var2fold gene BRCA1 --max-variants 10
```

For development, the notebooks and the site:

```bash
git clone https://github.com/amarcos20/var2fold && cd var2fold
python -m venv .venv && source .venv/bin/activate
pip install -e ".[alphagenome,dev]"    # add ,notebook for the notebooks (matplotlib, papermill)

cp .env.example .env    # then edit .env and set ALPHAGENOME_API_KEY
```

You can request a free non-commercial AlphaGenome API key at <https://deepmind.google.com/science/alphagenome>.

## Usage

> Quote variant strings: an unquoted `>` in `C>T` is a shell redirect.

```bash
# TP53 R175H hotspot: regulatory effect in transverse colon + AlphaFold model
var2fold variant 'chr17:7675088:C>T' --condition UBERON:0001157

# ...also summarise raw REF/ALT RNA-seq and DNase tracks
var2fold variant 'chr17:7675088:C>T' --outputs RNA_SEQ DNASE

# Compare conditions side by side: colon, liver, blood CD14+ monocytes
var2fold variant 'chr17:7675088:C>T' \
    -c UBERON:0001157 -c UBERON:0002107 -c UBERON:0000178_CL:0001054

# Protein-coding genes in a region, their predicted signal, and structures
var2fold region chr17:7668421-7687490 --max-genes 5

# Batch: every variant in a VCF -> one summary table (VEP annotation is batched)
var2fold vcf examples/tp53_hotspots.vcf --max-variants 25

# Start from a gene: its 10 most trusted pathogenic missense variants in ClinVar
var2fold gene BRCA1 --max-variants 10

# ...or splice-site variants, where AlphaGenome is most informative
var2fold gene CFTR --consequence splice --max-variants 10

# ...or its benign variants, as a contrast set
var2fold gene TP53 --significance benign,likely_benign --max-variants 10

# Structure only (no API key required)
var2fold structure P04637 --residue 175

# Annotation + structure, skipping AlphaGenome
var2fold variant 'chr17:7675088:C>T' --no-alphagenome
```

Each run prints a summary and writes:

- `results/<query>.json`: the full validated `PipelineResult`
- `results/<query>_scores.csv`: every AlphaGenome variant score in tidy form (condition, output type, scorer, track, gene, biosample, raw score)
- `results/<query>_conditions.csv`: effect scores pivoted with one column per condition (when there are several)
- `results/<query>_tracks.csv`: raw-track summaries when `--outputs` is given (REF/ALT sums, log2FC, max |Δ|, top track)
- `results/<query>_<AF entry>.html`: an interactive 3D viewer (open in any browser), with the structure embedded and coloured by pLDDT and the mutated residue highlighted
- `data/structures/AF-<acc>-F1-model_v*.pdb`: the downloaded structure
- `gene` mode: `results/<GENE>_clinvar_<consequence>.vcf` (the exact selection, dated and re-runnable with `vcf`) and `results/<GENE>_clinvar_<consequence>_summary.csv`
- `gene` and `vcf` modes: `<stem>_viewer.html` (all variants on one interactive structure) and `<stem>_provenance.json` (versions and parameters behind the run)
- `vcf` mode: `results/<vcf>_summary.csv`, with one row per (variant, condition). Columns: gene, protein change, ClinVar, gnomAD AF, AlphaMissense score and class, residue pLDDT, representative RNA LFC, splicing and accessibility effects, and the mechanism hypothesis. Add `--reports` for per-variant JSON/HTML.

### Python API

```python
from var2fold.config import Settings
from var2fold.models import GenomicVariant
from var2fold.pipeline import GenomeToStructurePipeline

pipeline = GenomeToStructurePipeline(Settings.from_env())
result = pipeline.run_variant(
    GenomicVariant.parse("chr17:7675088:C>T"),
    conditions=["UBERON:0001157", "UBERON:0000178_CL:0001054"],
)
print(result.structures[0].residue_plddt)
for vs in result.variant_scores:
    print(vs.label, [(s.output_type, s.top_score) for s in vs.effects()][:3])
```

### Case study: TP53 cancer hotspots

[`notebooks/tp53_hotspots.ipynb`](notebooks/tp53_hotspots.ipynb) runs the whole pipeline on [`examples/tp53_hotspots.vcf`](examples/tp53_hotspots.vcf), which holds seven cancer hotspots plus the common P72R polymorphism, and asks whether the hotspots act through structure or regulation. Regenerate it with `python notebooks/build_notebook.py` (install the `notebook` extra first).

![pLDDT along p53 with the hotspots marked](docs/img/tp53_plddt_profile.png)

![AlphaGenome effect scores per variant](docs/img/tp53_effects.png)

| variant | change | residue pLDDT | RNA LFC | splicing | accessibility |
|---|---|---:|---:|---:|---:|
| chr17:7676154:G>C | P72R (polymorphism) | 48.3 | +0.021 | +0.230 | +0.007 |
| chr17:7675088:C>T | R175H | 96.6 | +0.005 | +0.144 | −0.016 |
| chr17:7674872:T>C | Y220C | 97.7 | +0.009 | **+0.503** | +0.020 |
| chr17:7674220:C>T | R248Q | 97.3 | −0.007 | +0.226 | −0.045 |
| chr17:7673802:C>T | R273H | 98.6 | −0.005 | +0.087 | −0.032 |

*Transverse colon, 1 Mb context, abridged. All hotspots are ClinVar (likely) pathogenic.*

All hotspots sit in the confidently predicted DNA-binding domain, which fits a structural mechanism. Predicted regulatory effects are small, with one exception: Y220C's splicing score, a testable hypothesis rather than a finding. The notebook discusses the results and their caveats.

### Any gene: the gene report notebook

[`notebooks/gene_report.ipynb`](notebooks/gene_report.ipynb) is a parameterised template. It runs the `gene` workflow and draws the figures, and it writes the conclusions from the data, so it works for any gene without editing:

```bash
papermill notebooks/gene_report.ipynb results/BRCA1_report.ipynb -p gene BRCA1 -p max_variants 10
papermill notebooks/gene_report.ipynb results/CFTR_report.ipynb -p gene CFTR -p consequence splice
papermill notebooks/gene_report.ipynb results/BRAF_report.ipynb -p gene BRAF -p use_alphagenome False
```

Parameters: `gene`, `consequence` (`missense`, `coding`, `splice`, `any`), `significance`, `max_variants`, `conditions`, `sequence_length`, `use_alphagenome`, `out_dir`. Protein domains come from UniProt automatically.

**Executed example:** [`notebooks/examples/BRCA1_report.ipynb`](notebooks/examples/BRCA1_report.ipynb), with 10 expert-panel pathogenic missense variants.

![pLDDT along BRCA1 with the ClinVar variants and UniProt domains](docs/img/brca1_plddt_profile.png)

![AlphaGenome effect scores for the BRCA1 variants](docs/img/brca1_effects.png)

All ten variants are coding missense changes. Most sit in the folded RING and BRCT domains (median pLDDT 93.7). Two of them, D1692H (+9.6) and E1559K (+8.3), get splicing scores roughly 40× the median. Both sit on the last base of an exon, and VEP independently annotates exactly these two as `splice_region_variant`. The model is flagging variants whose damage may come from mis-splicing as well as from the amino-acid change. This is a prediction to check against RNA evidence, not a classification.

### Project site (GitHub Pages)

[`docs/`](docs/) is a static site, with a landing page, the benchmark notebook as HTML and, for each case study, a 3D viewer, the executed notebook and a `provenance.json`. Rebuild it with:

```bash
python scripts/build_site.py
```

The variants come from fixed, dated VCFs in [`examples/`](examples/) and the AlphaGenome scores come from the local cache, so a rebuild costs no API quota. To publish, open the repository settings, choose **Pages**, then **Deploy from a branch**: `main`, folder `/docs`.

Each page shows the generation date and the versions used (Ensembl release, AlphaFold DB model, AlphaGenome SDK and window, ClinVar query date). The sources keep changing, so a page is a snapshot, not a live result. AlphaGenome outputs are shown under its [Terms of Service](https://alphagenome.google/terms): non-commercial research use, no clinical decision-making, and no training of other models.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ALPHAGENOME_API_KEY` | (required for predictions) | AlphaGenome API key |
| `VAR2FOLD_CACHE_DIR` | `.cache` | AlphaGenome response cache |
| `VAR2FOLD_DATA_DIR` | `data` | Downloaded structures |
| `VAR2FOLD_HTTP_TIMEOUT` | `30` | REST timeout (seconds) |
| `NCBI_API_KEY` | (optional) | Raises the NCBI E-utilities limit for `gene` from 3 to 10 requests/s |

## Development

```bash
pytest --cov=var2fold   # 131 offline tests, ~93% coverage, no network or API key
ruff check . && ruff format --check .
```

Every HTTP dependency (Ensembl, UniProt, AlphaFold DB, NCBI E-utilities) is replaced by a recording `FakeSession` (`tests/fakes.py`), and the AlphaGenome model by small fakes. The suite therefore covers the end-to-end pipeline and CLI, batching, caching and error paths deterministically. CI (`.github/workflows/ci.yml`) runs lint and tests on Python 3.11 to 3.14.

**Releasing:** bump `version` in `pyproject.toml`, commit, then push a matching tag (`git tag v0.1.1 && git push origin v0.1.1`). `.github/workflows/release.yml` builds the package and publishes it to PyPI with trusted publishing (no token in the repository).

## Reproducible environment (Apptainer)

`container/var2fold.def` builds an image with a fixed Python and the runtime dependencies pinned in `container/requirements.lock`:

```bash
apptainer build var2fold.sif container/var2fold.def
apptainer run --env-file .env var2fold.sif gene TP53 --out out/
```

The provenance file of each run records the image name (`software.container`) and the versions of pandas, biopython, requests, pydantic and numpy (`software.packages`), so a result can be tied to the environment that produced it. Regenerate the lock file when dependencies change.

## Limitations

- Human (GRCh38) only.
- `gene` mode selects ClinVar variants by review status, then spreads ties evenly along the gene. The selection is therefore not a random sample of the gene's variants. ClinVar changes monthly; the saved VCF keeps a run reproducible.
- The AlphaGenome 2 tidy output has raw scores only (no quantile normalisation), so magnitudes are comparable within a scorer but not across scorers.
- Raw-track summaries (`--outputs`) are deliberately coarse (window sums and max |Δ|). Use the variant scores for interpretation.
- AlphaFold DB models are monomer predictions. pLDDT measures model confidence, not the effect of the mutation. Very long proteins (e.g. BRCA2) have no model served by the AlphaFold DB API.
- The benchmark covers missense variants in six well-studied genes. Of the dedicated predictors only AlphaMissense is compared, and its AUC is probably optimistic (its cut-offs were calibrated on ClinVar).
- The splicing threshold behind the mechanism hypothesis comes from missense variants in transverse colon with a 1 Mb window. With other tissues, windows or variant types treat it as indicative.

## Licence & attribution

Code: [MIT](LICENSE). AlphaGenome outputs are subject to the [AlphaGenome Terms of Use](https://deepmind.google.com/science/alphagenome). AlphaFold DB data is CC-BY-4.0 (Jumper et al. 2021; Varadi et al. 2024). AlphaMissense predictions are CC-BY-4.0 (Cheng et al. 2023).
