# Cross-Domain Turkish Sentiment Analysis Using Transformer Models

CENG499 Graduation Project – Hasan Kalyoncu University, Computer Engineering Department

**Team:** İlke ÇERÇİ, Mustafa ABLAK

**Supervisor:** Dr. Saed ALQARALEH

## Research Question

How well do Turkish sentiment analysis models generalize across domains, and how do the following factors influence cross-domain generalization?

- **Class imbalance** – natural, class-weighted, balanced and size-matched training conditions
- **Training-data quantity** – size-matched controls
- **Source-domain diversity** – single-domain vs. leave-one-domain-out (multi-domain) training
- **Domain-identification quality** – keyword-based vs. machine-learning vs. original HUMIR domain labels

The goal is not only to find the model with the highest score, but to understand *why* performance changes under domain shift.

## Data

Binary sentiment classification (Positive / Negative) on four Turkish domains, derived from the `winvoker/turkish-sentiment-analysis-dataset` (Hugging Face). Neutral samples, conflicting labels and duplicates are removed.

| Domain | Source | Train | Validation | Test | Negative share |
|---|---|---|---|---|---|
| Product Reviews | urun_yorumlari | 163,823 | 23,403 | 46,808 | 6.3% |
| Movie Reviews | HUMIR (Type = movie) | 37,261 | 5,323 | 10,646 | 50.1% |
| Hotel Reviews | HUMIR (Type = hotel) | 7,812 | 1,116 | 2,232 | 50.5% |
| Tweets | tweet-pn | 7,735 | 1,105 | 2,210 | 44.9% |
| **Total** | | **216,631** | **30,947** | **61,896** | |

- **Current dataset version: V3.** Partitions are 70/10/20, stratified by domain + sentiment label (seed 42), and are never changed by later experiments.
- **HUMIR Movie/Hotel separation** uses the original HUMIR `Type` labels (`Alaettin/Humir-Sentiment-Datasets`). The keyword-based (`domain_keyword`) and ML-based (`domain_ml`) domain assignments are kept as additional columns for the domain-identification experiments.
- **Balanced training set** (`train_4domain_balanced_v3.csv`): majority class randomly undersampled per domain, training partition only.
- **External validation set** (movie reviews, rating-based labels): kept completely separate from training, checkpoint selection and tuning. The leak-free deduplicated and manually audited version (**V4.1**, `external_validation_final_v4_1.csv`, MD5 `3155c9efbf6087fb05cbdb912f72f980`) contains **46,160** samples (**39,217** Positive, **6,943** Negative) after removing **2,223** exact/near-duplicate and conflicting-label samples from V3 (`48,383` samples).
- Data files and trained checkpoints are **not** stored in this repository (`data/` and `models/` are git-ignored); they are shared on Google Drive in `CENG499_cross_domain_sentiment/`: trained checkpoints in `models/`, and a complete copy of the earlier project Drive folder in `school_drive_archive/`. The checkpoint inventory (`results/checkpoint_inventory*.csv`) lists the size and SHA-256 checksum of every checkpoint.

## Experimental Protocol

- **Models:** TF-IDF + Logistic Regression (baseline); BERTurk (`dbmdz/bert-base-turkish-cased`); XLM-RoBERTa-base (`FacebookAI/xlm-roberta-base`, revision `e73636d`); ModernBERT-TR-base (`ytu-ce-cosmos/modernbert-tr-base`, revision `d16b9da`).
- **Transformer configuration (shared protocol):** learning rate 2e-5 with linear decay and no warmup, effective batch size 16, 3 epochs, weight decay 0.01, maximum sequence length 256, dynamic padding. Every model is trained independently from the original pretrained checkpoint. Physical batch size and mixed precision are fixed per architecture: BERTurk 16 × 1, fp16; XLM-RoBERTa 8 × 2 (gradient accumulation), fp16; ModernBERT-TR 4 × 4, bf16.
- **Same training samples:** XLM-RoBERTa and ModernBERT-TR use exactly the training sample IDs of the corresponding BERTurk runs (checked by an assertion before every run).
- **XLM-RoBERTa warmup analysis:** after several original XLM-RoBERTa runs stayed in an all-positive state, the 12 XLM-RoBERTa runs are repeated with a linear warmup over 10% of the planned optimizer steps as a separate optimization-sensitivity analysis (advisor, 15 December). The protocol (`reports/xlmr_warmup_protocol.md`) was committed before the runs; the original runs remain the primary comparison.
- **Checkpoint selection:** best validation Macro-F1 on the **source-domain** validation set. Target-domain test sets are used only for evaluation and never influence training decisions.
- **Evaluation:** every model is evaluated on the test sets of all four domains (in-domain + cross-domain).
- **Metrics:** accuracy, Macro-F1 (primary), per-class precision / recall / F1, confusion matrix, share of positive and negative predictions, and
  `Transfer Loss = target in-domain Macro-F1 − cross-domain Macro-F1` (positive = performance drop).
- **Seeds:** 42, 123 and 2026 for every transformer experiment (mean ± standard deviation reported; paired bootstrap 95% confidence intervals with 10,000 resamples); Logistic Regression with seed 42.
- **Further evaluation:** clean test subsets without train/validation overlap (notebooks 14, 14b), probability and threshold analysis with thresholds selected on source validation data only (15), and the frozen external set V4.1 (18).
- **Reproducibility:** every run stores its training configuration, seeds, dataset versions (file MD5 hashes), model revision, hardware, training log, validation results and predictions, and per-sample test predictions with stable sample IDs and class probabilities. Checkpoints are stored on Google Drive.

## Repository Structure

```
notebooks/   Jupyter notebooks (numbered in the order of the project)
src/         Shared code (common_eval.py: metrics, sample IDs, prediction format, dataset hashes)
results/     Metrics, predictions, logs and configurations of every run
reports/     Reports sent to the supervisor
data/        (git-ignored) dataset files from Google Drive
models/      (git-ignored) trained checkpoints, also stored on Google Drive
```

### Notebooks

| Notebook | Content |
|---|---|
| `01_data_preprocessing_and_split_V3` | Data cleaning, HUMIR Movie/Hotel separation, V3 train/val/test split, balanced training set |
| `02_external_validation_dataset` | External validation dataset (first version) |
| `03_external_validation_dataset_V3` | External validation dataset, corrected rating filter and overlap removal (V3) |
| `04_logistic_regression_baseline_v3` | TF-IDF + Logistic Regression in-domain baseline on V3 (`_v2` and the unnumbered version are earlier versions) |
| `05_berturk_movie_initial_v3_seed42` | Initial BERTurk experiment (Movie Reviews) |
| `06_humir_domain_identification` | HUMIR domain identification: keyword (A) vs. TF-IDF + LR (B) vs. original labels (C) |
| `07_external_near_duplicate_analysis_v3` | Exact/near-duplicate and label-conflict cleaning of the external validation set (V3 → V4 / V4.1, 46,160 samples) |
| `08_berturk_natural_all_domains_seed42` | BERTurk natural training on all four domains, 4 × 4 in-domain / cross-domain results |
| `09_berturk_product_conditions` | Product Reviews: natural, class-weighted, balanced and size-matched training (seeds 42, 123, 2026) |
| `10_lr_cross_domain_baseline` | TF-IDF + Logistic Regression 4 × 4 in-domain and cross-domain baseline |
| `11_multi_domain_lodo_preparation` | Leave-one-domain-out configurations (preparation only, no training) |
| `12_summary_analysis` | Summary tables and heatmaps of the BERTurk and LR runs |
| `13_berturk_runner` | All BERTurk runs: natural training on four domains, Product conditions, sampling-sensitivity runs, LODO L1/L2/L3 and single-source controls (seeds 42, 123, 2026) |
| `14_main_overlap_sensitivity` | Train/validation/test overlap analysis, clean test subset, cross-domain contamination list; BERTurk clean-subset results |
| `14b_overlap_new_architectures` | Clean-subset evaluation (XLM-R, ModernBERT-TR) and clean-validation threshold sensitivity (all 3 architectures) |
| `15_probability_threshold_analysis` | AUROC, average precision, Brier score, ECE, reliability diagrams; Macro-F1 at 0.5 and at the source-validation threshold (BERTurk) |
| `16_statistical_analysis` | Three-seed matrices and paired bootstrap comparisons (BERTurk conditions, BERTurk vs LR, LODO) |
| `17_xlmr_runner` | XLM-RoBERTa-base Product Reviews training conditions (seeds 42, 123, 2026) |
| `17_modernbert_tr_runner` | ModernBERT-TR Product Reviews training conditions (seeds 42, 123; RTX 3050 Ti) |
| `17_modernbert_tr_seed2026_runner` | ModernBERT-TR Product Reviews training conditions (seed 2026; RTX 4060) |
| `17_xlmr_warmup_runner` | XLM-RoBERTa with 10% learning-rate warmup (optimization-sensitivity analysis, 12 runs) |
| `18_external_evaluation` | External validation (V4.1) of LR and XLM-R, LR refit check, checkpoint inventory (Mustafa's machine) |
| `18_external_evaluation_ilke` | External validation (V4.1) of BERTurk and ModernBERT-TR, checkpoint inventory (İlke's machine) |
| `19_three_architecture_comparison` | BERTurk vs XLM-R vs ModernBERT-TR: all metrics, condition effects, paired bootstrap, external V4.1 |
| `archive/` | Pilot run and early dataset analysis |

### Result folders

Each run is stored in `results/<model>_<source-domain>_<condition>_seed<seed>/` with the same layout:

| File | Content |
|---|---|
| `training_args.json`, `environment.json` | Training configuration, seeds, dataset versions, training-set size and class distribution, optimizer steps, training time, hardware |
| `train_log.csv`, `val_metrics.json` | Training log, validation loss and Macro-F1 per epoch, selected checkpoint |
| `test_metrics_full.csv` | All metrics on the four test sets |
| `predictions_<domain>.csv` | Per-sample predictions: `sample_id`, text, true label, predicted label, class probabilities |

Summary tables and heatmaps are in `results/summary_*`. The corresponding checkpoint is `models/<same folder name>` on Google Drive.

## Results So Far

### In-domain Macro-F1 (seed 42)

| Domain | Logistic Regression | BERTurk |
|---|---|---|
| Product Reviews | 0.734 | 0.861 |
| Movie Reviews | 0.913 | 0.945 |
| Hotel Reviews | 0.959 | 0.984 |
| Tweets | 0.847 | 0.916 |

### BERTurk cross-domain Macro-F1 (natural training, seed 42; rows = source, columns = target)

| Source \ Target | Movie | Product | Hotel | Tweets |
|---|---|---|---|---|
| Movie | **0.945** | 0.674 | 0.918 | 0.602 |
| Product | 0.830 | **0.861** | 0.923 | 0.522 |
| Hotel | 0.864 | 0.749 | **0.984** | 0.639 |
| Tweets | 0.352 | 0.487 | 0.392 | **0.916** |

### Product Reviews training conditions (BERTurk, mean of seeds 42 / 123 / 2026)

| Condition | Training samples | Product (in-domain) | Movie | Hotel | Tweets |
|---|---|---|---|---|---|
| Natural | 163,823 | 0.861 | 0.836 | 0.924 | 0.561 |
| Class-weighted | 163,823 | 0.863 | 0.848 | 0.931 | 0.586 |
| Balanced | 20,694 | 0.761 | 0.910 | 0.954 | 0.646 |
| Size-matched natural | 20,694 | 0.838 | 0.837 | 0.917 | 0.608 |

Balanced training improves cross-domain Macro-F1 on all three targets, while the size-matched control does not, indicating that the gain comes from class balancing rather than from the smaller training set. The gain is accompanied by a drop in in-domain Macro-F1. Full tables (standard deviations, transfer loss, class-level results) are in `results/summary_berturk_product_conditions/`.

### Three architectures, Product Reviews source (mean of seeds 42 / 123 / 2026, Macro-F1)

| Architecture | Condition | Product (in-domain) | Movie | Hotel | Tweets | External V4.1 |
|---|---|---|---|---|---|---|
| BERTurk | Natural | 0.861 | 0.836 | 0.924 | 0.561 | 0.850 |
| BERTurk | Balanced | 0.761 | 0.910 | 0.954 | 0.646 | 0.802 |
| XLM-RoBERTa | Natural | 0.692 | 0.552 | 0.551 | 0.426 | 0.636 |
| XLM-RoBERTa | Balanced | 0.753 | 0.866 | 0.934 | 0.587 | 0.764 |
| ModernBERT-TR | Natural | 0.870 | 0.859 | 0.941 | 0.515 | 0.863 |
| ModernBERT-TR | Balanced | 0.780 | 0.912 | 0.958 | 0.647 | 0.825 |

ModernBERT-TR is slightly better than BERTurk on Product, Movie and Hotel and weaker on Tweets. The effect of balanced training is consistent across architectures. Several original XLM-RoBERTa runs under the imbalanced conditions did not train properly (see the warmup analysis above). All conditions, standard deviations and bootstrap results are in `results/architecture_comparison/` and `reports/Three_Architecture_Comparison_Report.pdf`.

## Status

- [x] Data preparation (V3) and HUMIR domain identification comparison
- [x] Logistic Regression in-domain baseline
- [x] BERTurk natural training on all four domains
- [x] BERTurk Product Reviews training conditions (3 seeds)
- [x] Leave-one-domain-out configurations prepared
- [x] External validation set cleaning (V4.1, frozen)
- [x] Logistic Regression 4 × 4 cross-domain baseline
- [x] Multi-domain (leave-one-domain-out) training with size-matched controls (BERTurk, 3 seeds)
- [x] Overlap analysis and clean test subsets
- [x] Probability, threshold and statistical (paired bootstrap) analysis
- [x] XLM-RoBERTa-base and ModernBERT-TR-base, Product conditions (3 seeds)
- [x] External validation V4.1 of all models
- [x] Three-architecture comparison
- [ ] XLM-RoBERTa warmup analysis (running)
- [ ] Checkpoint transfer to Google Drive with checksum verification
- [ ] Final report
- [x] Domain-identification comparison: keyword-based vs ML-based vs original HUMIR labels (labelling accuracy, notebook 06)
- [ ] Effect of domain-label quality on cross-domain sentiment results (proposed to the supervisor on 15 December; otherwise future work)
- [ ] 256 vs. 512 tokens: truncation analysis on the existing predictions (proposed to the supervisor on 15 December; all runs use 256 tokens)

## Reproducing the Experiments

1. **Environment** (tested with Python 3.11, PyTorch 2.15 + CUDA 13.2, Transformers 5.23; exact package versions of each run are in its `environment.json`):
   ```
   conda create -n bitirme python=3.11
   conda activate bitirme
   pip install torch --index-url https://download.pytorch.org/whl/cu132
   pip install transformers datasets accelerate huggingface_hub scikit-learn pandas matplotlib notebook ipykernel ipywidgets
   ```
2. **Data:** copy `train_4domain_natural_v3.csv`, `val_4domain_natural_v3.csv`, `test_4domain_natural_v3.csv`, `train_4domain_balanced_v3.csv` and `external_validation_final_v4_1.csv` from Google Drive into `data/`. The notebooks check the MD5 hashes (V3: train `ce403e19…`, val `d0db5b10…`, test `75b916c7…`, balanced `a8b82308…`; V4.1: `3155c9ef…`).
3. **Training** (start Jupyter from the repository root; every runner has a `SMOKE_TEST` switch for a quick end-to-end test, skips finished runs and resumes interrupted runs from the last epoch checkpoint):
   - BERTurk: `13_berturk_runner`
   - XLM-RoBERTa: `17_xlmr_runner`; warmup analysis: `17_xlmr_warmup_runner`
   - ModernBERT-TR: `17_modernbert_tr_runner` (one copy per seed group)
   Results are written to `results/<model>_<source>_<condition>_seed<k>/`, checkpoints to `models/<same name>/`.
4. **Analysis** (no GPU needed except notebook 18): `14` / `14b` overlap and clean subsets → `15` probability and thresholds → `16` statistics → `18` external V4.1 (set `MACHINE` to the machine that holds the checkpoints) → `19` three-architecture comparison.
5. **Using the saved checkpoints instead of retraining:** copy the model folders from `CENG499_cross_domain_sentiment/models/` on Google Drive into `models/` and compare the SHA-256 of `model.safetensors` with the checkpoint inventory.

Hardware: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB (BERTurk; ModernBERT-TR seeds 42 and 123) and NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (XLM-RoBERTa; ModernBERT-TR seed 2026). The GPU of every run is recorded in its `environment.json`.
