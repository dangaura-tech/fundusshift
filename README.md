# FundusShift

[![DOI](https://zenodo.org/badge/1444002583.svg)](https://doi.org/10.5281/zenodo.23911966)

Code, results and supplementary material for:

> **FundusShift: A Benchmark for Accuracy and Calibration of Fundus Classifiers under Source Shift.**
> Dang Truong Minh Le, VNU-HCM High School for the Gifted and Vietnam National University, Ho Chi Minh City, Vietnam (student230409@ptnk.edu.vn).

**FundusShift** is a source-held-out benchmark of normal (N), diabetic retinopathy (D) and glaucoma (G) colour fundus photographs from fifteen public collections. It evaluates the accuracy and reliability (calibration, selective prediction, conformal sets) of 818 fine-tuned, frozen, prompt-based and domain-generalization configurations and four multimodal LLMs under one protocol, with 50 random source rotations.

**LOTUS** is the low-capacity reference method of the paper (not a new architecture): on a frozen MedSigLIP encoder, a bag of regularized linear heads on mean patch tokens, each trained without one development source, fused with zero-shot text scores (about 8,000 trained parameters). Chosen without held-out data, it reaches a balanced accuracy of 0.780 over the 50 rotations (0.789 for the test-informed configuration) against 0.746 for the strongest probe and 0.777 for the probe fused with the same text, with an expected calibration error of 0.035 against 0.084 and 0.043. Its ablations show that class-balanced short training and text fusion carry the gain, not the bag. The *initial design* (LOTUS plus a between-site projection) is reported alongside it.

**Paper (PDF, 15 pages):** [view online](https://github.com/dangaura-tech/fundusshift/blob/main/paper/main.pdf) · [download](https://github.com/dangaura-tech/fundusshift/raw/main/paper/main.pdf)

**Supplementary material (PDF, 46 pages):** [view online](https://github.com/dangaura-tech/fundusshift/blob/main/paper/supplementary.pdf) · [download](https://github.com/dangaura-tech/fundusshift/raw/main/paper/supplementary.pdf)

## Main results

- Choosing the configuration in each rotation from development data only (leave-one-source-out; the selection-free estimate) gave balanced accuracy 0.780 against 0.746 for the strongest probe (higher on 39 of 50) and ECE 0.035 against 0.084 (lower on 47 of 50); against the probe fused with the same text it is level in accuracy (+0.003) and better calibrated (0.035 against 0.043).
- LOTUS itself, an exploratory configuration chosen with held-out results, reached 0.789 over 50 rotations (three seeds; higher than the probe on 43 of 50) and ECE 0.034.
- Source-level uncertainty (fourteen sources resampled): the selection-free gain over the probe is +0.034 (95% interval -0.003 to 0.072) and +0.001 over the probe fused with the same text; calibration and meeting operating targets are the robust advantages. On the published split, nested selection picks the initial design (0.815).
- Six refinements fixed before the run (class-by-source balanced sampling, out-of-source stacking, a text-anchored head, and combinations) improved development leave-one-source-out scores by up to +0.028 bAcc, but none beat LOTUS over the 50 rotations (Suppl. S12).
- Validation barely ranks fine-tuned models at unseen sources (Spearman 0.05); development-tuned risk, conformal and specificity targets break at new sources; glaucoma is the weakest class.
- Leave-one-source-out thresholds kept a 10% risk target on 42 of 50 rotations instead of 19.
- Fine-tuned ConvNeXt-T (CE, Group DRO), retrained on ten rotations, trailed LOTUS on all ten (bAcc 0.663 and 0.652 against 0.781; ECE 0.136 and 0.113 against 0.038).
- The linear probe fused with the same text scores comes within 0.012 of LOTUS; the bag adds no more than seed averaging; class-balanced resampling is the key recipe component.
- External cohort Messidor-2 (France, DR; protocol fixed before scoring): DR vs normal AUROC 0.823 (referable DR 0.948), ECE 0.058. G1020 (Germany, glaucoma) was not learnable from the features even within the cohort, so it cannot test glaucoma transfer.
- Label-free per-site feature standardization lowered bAcc on all 50 rotations (negative result).
- Per held-out source, LOTUS bAcc ranged from 0.563 (AFIO) to 0.932 (SUSTech-SYSU), and the pooled 80% coverage target fell short at ten of fourteen sources; stricter label protocols lowered bAcc (0.788 to 0.757; Suppl. S11).

**Known issue (institution overlap).** FIVES (test) and GRAPE (development) were both collected at the Second Affiliated Hospital of Zhejiang University; the `family` column of `splits_final.csv` labels GRAPE `WENZHOU_CHINA`, which is wrong. Held-out units are therefore collections, one pair of which shares a hospital. Suppl. S13 re-runs the rotations with the two tied to one side and reports the published split without FIVES; conclusions are unchanged.

## Repository layout

| Path | Content |
|---|---|
| `fsbench/` | Benchmark construction: label mapping, manifest, duplicate and near-duplicate detection (vessel signature + NCC), leakage-grouped splits, audit, image processing |
| `configs/` | Source catalogue and the released benchmark configuration |
| `scripts/` | Download and extraction helpers for the public sources; `revision.sbatch` and `extra.sbatch` for the LOTUS runs on a SLURM cluster |
| `baselines/`, `experiments/` | Feature extraction, all baselines, calibration, evaluation, statistics, LOTUS and its ablations |
| `results/` | Saved result tables behind every number in the paper (CSV; large tables gzipped); LOTUS in `results/revision/`, `results/lotus/` and `results/extra/` |
| `paper/main.pdf`, `paper/supplementary.pdf` | The paper and the supplementary material |
| `paper/latex/` | LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`), generated tables and figures, and the scripts that build them: `make_assets.py` (main paper), `make_supp.py`, `make_supp_extra.py` and `make_supp_review.py` (supplement) |
| `docs/` | Evaluation protocols (`protocol.md`, `protocol_external.md`, `protocol_site_adapt.md`), datasheet, frozen configuration of the initial design, pretraining-overlap and ethics checks |

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GPU runs used Linux with one NVIDIA RTX 5000 Ada; LOTUS, the probes and all post-hoc analyses run on CPU from saved features. MedSigLIP and RETFound weights are gated: request access from their providers and point `FS_GATED` at the folder that holds them.

## Data

The benchmark is public on Hugging Face: https://huggingface.co/datasets/le-dang1haha/FundusShift (images under their source licences, `metadata/splits_final.csv` = the exact split used in the paper, leakage groups and duplicate lists). Every source keeps its own licence (see `configs/sources.yaml` and `docs/ethics_by_source.md`); `scripts/` and `fsbench/` rebuild the benchmark from the original downloads. Note that OIA-DDR is CC BY-NC-SA 4.0, so derived data is non-commercial.

Build order: `scripts/download_open.sh`, `scripts/extract.sh`, then `fsbench.prepare_labels`, `build_manifest`, `dedup`, `make_splits`, `audit`, `process_images`.

## Reproducing the paper

Set `DATA=<folder with bench/, processed/, runs/>`.

**1. Features and zero-shot scores**
```
python -m experiments.extract_features --bench $DATA/bench --images $DATA/processed --out $DATA/runs/features
python -m experiments.medsiglip_zeroshot --bench $DATA/bench --images $DATA/processed --features $DATA/runs/features --out $DATA/runs/medsiglip
python -m experiments.rptoken extract --bench $DATA/bench --images $DATA/processed --out $DATA/strata
```

**2. Benchmark** (fine-tuning, probes, prompt methods, DG methods, MCQ), then one evaluator for raw, TS and FTS
```
python -m experiments.finetune ...        # see --help of each module
python -m experiments.probe_calib ...
python -m experiments.coop ... ; python -m experiments.tipadapter ...
python -m experiments.robust_train ... ; python -m experiments.wiseft ...
python -m experiments.full_eval --bench $DATA/bench --runs $DATA/runs --features $DATA/runs/features --out results/full_eval
python -m experiments.paired_tests --bench $DATA/bench --runs $DATA/runs --views results/full_eval/views.csv --out results/paired_tests
```

**3. Initial design** (configuration in `docs/proposed_frozen_config.json`)
```
python -m experiments.top_dev_final fit --bench $DATA/bench --features $DATA/runs/features --zeroshot $DATA/runs/medsiglip --strata $DATA/strata --out $DATA/runs/top_dev
python -m experiments.top_dev_final eval --bench $DATA/bench --runs $DATA/runs --out results/top_dev
```

**4. Source rotations of the baselines, label scope and the development search**
```
python -m experiments.supplement rotation --bench $DATA/bench --runs $DATA/runs --features $DATA/runs/features --out results/supplement
python -m experiments.scope dev --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --out results/scope
```

**5. LOTUS: factorial ablation over the published split and the 50 rotations (three seeds), leave-one-region-out, and the leave-one-source-out reference.** On a SLURM cluster, `bash scripts/revision.sbatch submit` runs all three; otherwise:
```
python -m experiments.revision_runs rotation --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --out results/revision
python -m experiments.revision_runs region --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --features $DATA/runs/features --out results/revision
python -m experiments.revision_runs certify --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --out results/revision
```
Each accepts `--worker i --workers k`. Then copy the published-split logits into the runs folder and evaluate them:
```
mkdir -p $DATA/runs/lotus $DATA/runs/lantern
for s in 0 1 2; do cp results/revision/final/no_projection_s$s.npy $DATA/runs/lotus/logits_s$s.npy; cp results/revision/final/full_s$s.npy $DATA/runs/lantern/logits_s$s.npy; done
python -m experiments.extra_runs nested --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --out results/extra
python -m experiments.extra_runs recipe --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --features $DATA/runs/features --out results/extra
python -m experiments.extra_runs prior --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --revision results/revision --out results/extra
python -m experiments.extra_runs screen --bench $DATA/bench --strata $DATA/strata --zeroshot $DATA/runs/medsiglip --revision results/revision --out results/extra
python -m experiments.lotus_eval --bench $DATA/bench --runs $DATA/runs --out results/lotus
python -m experiments.lotus_rotation --bench $DATA/bench --logits results/revision/rot_logits --out results/lotus
python -m experiments.review_tables --bench $DATA/bench --images $DATA/processed --runs $DATA/runs --out results/lotus/review --method-dir lotus --method-name LOTUS --fig-dir paper/latex/figures
```

**6. External cohort, baselines and ablations added in the final version** (CPU except `external extract` and `rot_finetune`)
```
python -m experiments.external prep|extract|dedup|evaluate --root $ROOT      # Messidor-2 and G1020; scripts/external.sbatch
python -m experiments.external_learnability --root $ROOT                       # within-cohort check
python -m experiments.site_adapt rotation|external|summary --root $ROOT        # label-free site standardization
python -m experiments.review_baselines rotation|external|summary --root $ROOT  # probe + text, seed bag
python -m experiments.recipe_ablation --root $ROOT [--summary]                 # head recipe components
python -m experiments.rot_finetune --root $ROOT --k K --method ce|groupdro     # scripts/rot_finetune.sbatch
python -m experiments.sourcewise --root $ROOT --worker W --workers N [--summary]  # per-source reliability, label protocols (CPU)
python -m experiments.camera_ready regret|pubnested|srcboot                      # Suppl. S12 (CPU)
python -m experiments.lotus_plus dev|rotation|nested --root $DATA_ROOT --out results/lotus_plus  # refinements (CPU)
python -m experiments.lotus_plus_summary
```
`$ROOT` holds `data/`, `runs/` and `results/` as on the cluster.

**7. Tables, figures and PDFs**
```
FS_DATA=$DATA FS_RUNS=$DATA/runs python paper/latex/make_assets.py
FS_DATA=$DATA python paper/latex/make_supp.py
FS_DATA=$DATA FS_RUNS=$DATA/runs python paper/latex/make_supp_extra.py
python paper/latex/make_supp_review.py
python paper/latex/make_supp_camera.py
cd paper/latex && latexmk -pdf main.tex supplementary.tex
```

## Where each result comes from

| Paper item | Script | Saved table |
|---|---|---|
| Benchmark results and baseline reliability (Tables 2, 5; Fig. 1; Suppl. S5) | `experiments/full_eval.py` | `results/full_eval/` |
| LOTUS on the published split, paired tests (Table 5; Suppl. S5) | `experiments/lotus_eval.py` | `results/lotus/` |
| Rotations (Table 3, Fig. 2) | `experiments/supplement.py`, `experiments/revision_runs.py`, `experiments/lotus_rotation.py` | `results/supplement/rotation.csv`, `results/lotus/rotation_lotus.csv` |
| Rotation ablation, seeds, glaucoma-source and region analyses (Table 4, Fig. 3; Suppl. S6) | `experiments/revision_runs.py` | `results/revision/` |
| Selection without held-out data, input versus recipe, prior correction over rotations, screening thresholds (Sec. 5; Suppl. S6) | `experiments/extra_runs.py` | `results/extra/` |
| Shift-aware reference (Fig. 5; Suppl. S8) | `experiments/revision_runs.py certify` | `results/revision/certify_no_projection/` |
| Camera-ready figures: glaucoma site support (Fig. 3), operating targets on unseen sources (Fig. 5) | `paper/latex/make_figs_camera.py` | `paper/latex/figures/{glaucoma,promises}.pdf` |
| Review response: institution-tied rotations, full-scope protocol (Suppl. S13) | `experiments/institution.py`, `experiments/institution_summary.py` | `results/institution/` |
| Acquisition and framing shortcut audit, published split without FIVES (Suppl. S13) | `experiments/framing_audit.py` | `results/framing/` |
| External glaucoma cohorts ORIGA, Drishti-GS1, LAG (Sec. 6.6; protocol `docs/protocol_external_glaucoma.md`) | `experiments/external_glaucoma.py` | `results/external_glaucoma/` |
| More glaucoma sources in development (LAG, ORIGA); DG objectives on frozen MedSigLIP; one glaucoma source removed with the test side fixed (Suppl. S13) | `experiments/review3.py aug|dg|drop`, `experiments/institution_summary.py review3` | `results/review3/` |
| RETFound with its published fine-tuning recipe (layer-wise learning-rate decay; protocol `docs/protocol_retfound_llrd.md`; Suppl. S13) | `experiments/retfound_llrd.py` (GPU), `experiments/retfound_llrd_summary.py` | `results/retfound_llrd/` |
| G1020 label checks (permutation null, label agreement, pseudo-patient grouping; Suppl. S10) | `experiments/g1020_check.py` | `results/external/g1020_check.json` |
| Per-source, disease-level and scope tables, risk-coverage curves (Suppl. S4, S5) | `experiments/review_tables.py` | `results/lotus/review/` |
| Development ablation and design search (Suppl. S8) | `experiments/strata_gate*.py`, `experiments/rptoken.py` | `results/strata/` |
| Label-scope analysis | `experiments/scope.py` | `results/scope/` |
| Projection analysis, site and disease probes | `experiments/review_checks.py`, `experiments/site_probe.py` | `results/review/` |
| Patch-level evidence maps (initial design) | `experiments/evidence_maps.py` | figure in the supplementary material |
| External cohort (Sec. 6.6; Suppl. S10) | `experiments/external.py`, `experiments/external_learnability.py` | `results/external/` |
| Site standardization (Suppl. S10) | `experiments/site_adapt.py` | `results/site_adapt/` |
| Probe + text, seed bag, recipe ablation, fine-tuning over rotations (Sec. 6.2; Suppl. S9) | `experiments/review_baselines.py`, `experiments/recipe_ablation.py`, `experiments/rot_finetune.py` | `results/review_baselines/`, `results/recipe_ablation/`, `results/rot_finetune/` |
| Per-source reliability and label protocols (Secs. 6.1, 6.5, 7; Suppl. S11) | `experiments/sourcewise.py` | `results/sourcewise/` |
| Regret of validation selection, published-split nested selection, source-level bootstrap (Secs. 4, 5, 6.1; Suppl. S12) | `experiments/camera_ready.py` | `results/camera_ready/` |
| Refinements fixed before the run (Sec. 6.2; Suppl. S12; plan in the docstring) | `experiments/lotus_plus.py`, `experiments/lotus_plus_summary.py` | `results/lotus_plus/` |

## Licence

Code: MIT (see `LICENSE`). Data: each source keeps its own licence.
