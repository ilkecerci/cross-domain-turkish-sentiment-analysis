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
- **External validation set** (movie reviews, rating-based labels): kept completely separate from training, checkpoint selection and tuning. The leak-free deduplicated and manually audited version (**V4.1**, `external_validation_movie_v4_1.csv`, MD5 `3155c9efbf6087fb05cbdb912f72f980`) contains **46,160** samples (**39,217** Positive, **6,943** Negative) after removing **2,223** exact/near-duplicate and conflicting-label samples from V3 (`48,383` samples).
- Data files and trained checkpoints are **not** stored in this repository (`data/` and `models/` are git-ignored); they are shared on Google Drive in `CENG499_cross_domain_sentiment/` (`data/` and `models/`).

## Experimental Protocol

- **Models:** TF-IDF + Logistic Regression (baseline), BERTurk (`dbmdz/bert-base-turkish-cased`); XLM-RoBERTa-base and ModernBERT-TR-base are planned.
- **Transformer configuration:** learning rate 2e-5, effective batch size 16, 3 epochs, weight decay 0.01, maximum sequence length 256, fp16 and dynamic padding. Every model is trained independently from the original pretrained checkpoint.
- **Checkpoint selection:** best validation Macro-F1 on the **source-domain** validation set. Target-domain test sets are used only for evaluation and never influence training decisions.
- **Evaluation:** every model is evaluated on the test sets of all four domains (in-domain + cross-domain).
- **Metrics:** accuracy, Macro-F1 (primary), per-class precision / recall / F1, confusion matrix, share of positive and negative predictions, and
  `Transfer Loss = target in-domain Macro-F1 − cross-domain Macro-F1` (positive = performance drop).
- **Seeds:** 42 for all experiments; 123 and 2026 for the Product Reviews training conditions (mean ± standard deviation reported).
- **Reproducibility:** every run stores its training configuration, seeds, dataset versions (file MD5 hashes), training log, validation results, and per-sample test predictions with stable sample IDs and class probabilities. Checkpoints are stored on Google Drive.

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
| `14b_overlap_new_architectures` | Clean-subset evaluation (XLM-R, ModernBERT-TR) and clean-validation threshold sensitivity (all 3 architectures) |
| `17_modernbert_tr_seed2026_runner` | ModernBERT-TR Product Reviews training conditions (seed 2026) |
| `17_xlmr_runner` | XLM-RoBERTa-base Product Reviews training conditions (seeds 42, 123, 2026) |
| `18_external_evaluation` | External validation (V4.1) evaluation and calibration metrics for LR, XLM-R, and ModernBERT-TR |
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

## Status

- [x] Data preparation (V3) and HUMIR domain identification comparison
- [x] Logistic Regression in-domain baseline
- [x] BERTurk natural training on all four domains
- [x] BERTurk Product Reviews training conditions (3 seeds)
- [x] Leave-one-domain-out configurations prepared
- [ ] External validation set cleaning (V4)
- [ ] Logistic Regression 4 × 4 cross-domain baseline
- [ ] Multi-domain (leave-one-domain-out) training with size-matched controls
- [ ] Domain-identification quality experiments (A / B / C labels)
- [ ] 256 vs. 512 token comparison
- [ ] XLM-RoBERTa-base and ModernBERT-TR-base
- [ ] Final external validation and statistical analysis

## Reproducing the Experiments

1. Create the environment (tested with Python 3.11, PyTorch 2.15 + CUDA 13.2, Transformers 5.23):
   ```
   conda create -n bitirme python=3.11
   conda activate bitirme
   pip install torch --index-url https://download.pytorch.org/whl/cu132
   pip install transformers datasets accelerate scikit-learn pandas matplotlib notebook ipykernel
   ```
2. Download the V3 data files from Google Drive into `data/`.
3. Start Jupyter from the repository root and run the notebooks in `notebooks/`. The BERTurk notebooks have a `SMOKE_TEST` switch for a quick end-to-end test; notebooks 08 and 09 skip finished runs and resume interrupted runs from the last checkpoint.

Hardware used for the BERTurk experiments: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB).
