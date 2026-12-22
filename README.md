# PepLoop

**Sequence- and structure-aware peptide–HLA binding prediction under sequence-cluster shift**

Independent research portfolio | Harjot Kaur

**Release status:** Full benchmark executed in Google Colab. Original exported results and figures are included, alongside a post-run audit of saved predictions and metrics. Models were not independently re-fitted in the audit.

## Research question
Do precomputed docking-energy features improve classification of peptide–HLA binding over a sequence-only model when closely related peptide sequences are held out? This is an independently developed benchmark inspired by the OpenPep research direction, not an implementation of OpenPep or a collaboration.

## Data
Hunter, Moretti, Meiler and Harrison, [PepBind3D](https://huggingface.co/datasets/kunikohunter/PepBind3D), [DOI](https://doi.org/10.57967/hf/10466), CC BY 4.0. Experimental data originate from IEDB (Vita et al., Nucleic Acids Research 2019, DOI: 10.1093/nar/gky1006). The source reports 118,985 measurement rows, 112,561 peptide–allele pairs, 95 alleles and 25,622 distinct peptide sequences. Only the approximately 40 MB metadata.csv is downloaded; no docking structures are downloaded, generated or claimed as original. The release pins the revision used in the completed run: `3267c9c3a0098b4733ab4df6b9509e5939186dab`. Expected metadata SHA-256: `ce4e1094099fe282f1f1b3b72f1b85e9030c7fd528df5a63f1504c8e93e764b7`. The download is verified before fitting. This pin and hash check were added after the original benchmark; model and split logic are unchanged.

## Experimental design
- Use canonical nine-residue peptides and IC50 in nM only. Exclude flagged rows, self-templated structures, nonpositive/nonfinite measurements and missing alleles. Define binder as IC50 <= 500 nM (operational label). The execution counts are provided below. Reported assay ceilings above 500 nM are treated as nonbinder labels, not exact affinity values for regression. Do not mix Kd and IC50.
- Remove contradictory peptide–allele labels; aggregate duplicate consistent pairs by median. This is retrospective classification, not peptide generation or biological activity prediction.
- Compare a random pair holdout with a sequence-cluster holdout using three seeds (17,42,73). Connected components join 9mers with zero or one substitution (including transitive links); no such near-identical sequence can cross the clustered split. This is not a full homology or cold-target split. Group counts are split 80/20, not necessarily molecule counts. Each test set is untouched by model selection.
- Fixed model settings: prevalence baseline, one-hot sequence plus allele logistic regression, sequence RF, docking RF, combined RF. RF uses 100 trees, minimum leaf size 3 and sqrt feature subsampling. Imputation and encoders are fitted on training only. Docking features use eight provided energy summaries. No measured affinity or assay metadata enters the model.
- AUROC, average precision (AUPRC), Brier score; retrospective within-allele top-10% screening enrichment (ties handled by expected fractional hits). Report mean and SD across three seed-specific splits, not independent confidence intervals. Prevalence and split sizes are recorded.

## Results

### Data curation and holdouts
The source contained 118,985 measurement rows. After the fixed inclusion filters, 13,164 rows were eligible; two conflicting-label rows were removed, leaving 13,162 unique peptide–allele pairs, 5,710 distinct canonical 9mers, 46 alleles, 4,938 binders (37.52%) and 5,559 sequence clusters. The largest cluster contained 32 pairs.

| Holdout | Seed | Train pairs | Test pairs | Shared exact peptides | Shared one-position wildcard signatures |
|---|---:|---:|---:|---:|---:|
| Random pair | 17 | 10,529 | 2,633 | 1,326 | 11,941 |
| Random pair | 42 | 10,529 | 2,633 | 1,330 | 11,975 |
| Random pair | 73 | 10,529 | 2,633 | 1,338 | 12,043 |
| Sequence cluster | 17 | 10,567 | 2,595 | 0 | 0 |
| Sequence cluster | 42 | 10,552 | 2,610 | 0 | 0 |
| Sequence cluster | 73 | 10,550 | 2,612 | 0 | 0 |

Random-pair holdouts exclude identical peptide–allele pairs but may share peptide sequences across different alleles. Cluster holdouts prohibit exact sequence and one-substitution overlap. Wildcard signatures are not counts of peptide pairs.

### Predictive performance
Mean (sample SD) across the three split seeds. AUROC and AUPRC: higher is better; Brier: lower is better.

**Random pair holdout**

| Model | AUROC | AUPRC | Brier |
|---|---:|---:|---:|
| prevalence | 0.500 (0.000) | 0.375 (0.000) | 0.234 (0.000) |
| sequence_logistic | 0.850 (0.006) | 0.776 (0.010) | 0.150 (0.004) |
| sequence_RF | 0.881 (0.007) | 0.828 (0.013) | 0.143 (0.003) |
| docking_RF | 0.691 (0.018) | 0.561 (0.017) | 0.211 (0.005) |
| combined_RF | 0.849 (0.013) | 0.780 (0.019) | 0.159 (0.004) |

**Sequence cluster holdout**

| Model | AUROC | AUPRC | Brier |
|---|---:|---:|---:|
| prevalence | 0.500 (0.000) | 0.380 (0.006) | 0.236 (0.001) |
| sequence_logistic | 0.842 (0.006) | 0.756 (0.011) | 0.155 (0.003) |
| sequence_RF | 0.841 (0.005) | 0.773 (0.014) | 0.163 (0.001) |
| docking_RF | 0.694 (0.007) | 0.567 (0.015) | 0.211 (0.003) |
| combined_RF | 0.825 (0.009) | 0.746 (0.019) | 0.169 (0.003) |

### Retrospective screening efficiency
On clustered holdouts, the sequence RF achieved mean macro enrichment of 1.74 at the top 10% of eligible held-out pairs per allele, versus 1.71 for combined RF, 1.65 for sequence logistic, 1.39 for docking RF and 1.00 for the prevalence baseline. These are averages over seed-level unweighted means across eligible alleles (at least 20 held-out pairs and at least one binder). This is retrospective ranking, not a measured prospective hit rate.

### Interpretation
Sequence RF leads AUPRC under both split schemes; sequence logistic has the highest clustered AUROC and lowest clustered Brier score. Its clustered AUROC is nearly tied with sequence RF. Adding the eight docking-energy features to RF does not improve mean AUROC or AUPRC over sequence RF in either split. This does not demonstrate that structure is generally unhelpful: features are restricted to precomputed energy summaries, the model settings are fixed, and assay and structural-template effects are not resolved. Random pair results are more optimistic for several models because reused peptide sequences may be informative; differences are descriptive, not causal or statistically significant conclusions.

![AUROC comparison](figures/AUROC.png)

![Precision-recall and ROC curves on one clustered holdout](figures/cluster_holdout_curves.png)

The post-run audit independently verified all 13 original file hashes, all 30 metric rows, 78,580 held-out prediction records, 425 per-allele ranking records, and all six train/test split assignments. See [verification report](verification_report.json) and [seed-level metrics](results/metrics.csv). The raw source data and model fitting were not independently rerun.

## Run in Colab
Open the standalone notebook and Run all on CPU. Download the generated output archive. If access fails, check the dataset card and source availability, rather than substituting another dataset silently. CLI: install requirements and execute `python peploop.py`. Run `python test_smoke.py` for synthetic smoke testing. Direct executed dependency versions are recorded in `results/provenance.json` and `requirements-executed.txt`; this is not a full environment lock.

## Outputs
Metrics and aggregate tables, predictions and split assignments, curated pair/label table, per-allele ranking results, figures, data audit, provenance and SHA256 hashes. The real-data output archive is included in this release. The standalone notebook regenerates it. Run `python verify_outputs.py` from the repository root to audit exported files. The bundled smoke test is synthetic and is not research evidence.

## Limitations
HLA class I binding is a specialized model system, not general protein-target binding. The labels are experimental IC50 measurements but assay heterogeneity and censoring remain. Restriction to nine canonical residues excludes many therapeutic peptides. Sequence clusters only control one-substitution similarity, not broader homology, homologous alleles or source-study dependence. Docking energies are model-derived, not experimental affinities; template leakage may remain despite filtering flagged and self-templated records. All docking-based models assume precomputed structural scoring is available at deployment. No claim of prospective validation, actual laboratory screening, peptide synthesis or clinical efficacy. These results are from the executed Colab benchmark; further external validation is required. AI-assisted code was developed for author review and validation.

## License
Original project code: MIT. Source measurements, structures, and derived tables containing them: CC BY 4.0 with source attribution.
