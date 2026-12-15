# Additional Experimental Protocol: XLM-RoBERTa Learning-Rate Warmup (Optimization-Sensitivity Analysis)

**Project:** Cross-Domain Turkish Sentiment Analysis Using Transformer Models (CENG499)
**Team:** Mustafa Ablak, İlke Çerçi | **Supervisor:** Dr. Saed Alqaraleh
**Approved:** advisor's email of 15 December 2026 (Option 2)
**Status:** written and committed before any of the runs below were started

## 1. Motivation

Under the shared training protocol (learning rate 2e-5, no warmup, linear decay), several original XLM-RoBERTa runs under the imbalanced Product Reviews conditions predicted only the majority (positive) class for one or more epochs:

| Run | Validation Macro-F1 per epoch | Observation |
|---|---|---|
| `xlmr_product_reviews_sizematched_seed42` | 0.484, 0.484, 0.484 | never left the all-positive state; negative recall 0 on all four test sets |
| `xlmr_product_reviews_natural_seed42` | 0.484, 0.484, 0.548 | final training loss ≈ 0.43 (BERTurk ≈ 0.05) |
| `xlmr_product_reviews_weighted_seed42` | 0.484, 0.484, 0.662 | |
| `xlmr_product_reviews_weighted_seed123` | 0.484, 0.484, 0.674 | |
| `xlmr_product_reviews_natural_seed2026` | 0.484, 0.666, 0.701 | |
| `xlmr_product_reviews_sizematched_seed123` | 0.484, 0.640, 0.741 | |

0.484 is the validation Macro-F1 of predicting every review as positive. The in-domain Product Macro-F1 under natural training is 0.550 / 0.837 / 0.688 for seeds 42 / 123 / 2026 (BERTurk 0.861 ± 0.001, ModernBERT-TR 0.870 ± 0.001). Under balanced training XLM-RoBERTa is stable (0.753 ± 0.017).

**Hypothesis under test:** the instability is related to the absence of a learning-rate warmup. This is a hypothesis, not an assumed cause. The additional runs investigate it; other explanations (for example fp16 loss scaling, gradient behaviour, or the interaction of class imbalance and initialization) are examined with the diagnostics in section 6.

## 2. Status of the original experiments

- The 12 original XLM-RoBERTa runs (`results/xlmr_product_reviews_<condition>_seed<k>/`, notebook `17_xlmr_runner.ipynb`) are kept unchanged, including the unsuccessful runs, and are reported in full.
- They remain the **primary comparison** under the shared protocol (with BERTurk and ModernBERT-TR).
- The runs in this protocol form a **separate optimization-sensitivity analysis**.

## 3. Runs

12 runs: Product Reviews source, conditions natural, class-weighted, balanced and size-matched, seeds 42, 123 and 2026, **including the balanced condition**.

## 4. The only change: learning-rate warmup

Linear warmup from 0 to the learning rate over 10% of the total planned optimizer steps, followed by the same linear decay to 0 as in the original runs:

`warmup_steps = ceil(0.10 × planned optimizer steps)`, with
`planned optimizer steps = 3 epochs × ceil(ceil(n_train / 8) / 2)` (physical batch 8, gradient accumulation 2). This is the number of steps the Trainer performs; the runner asserts that the Trainer used exactly this number.

| Condition | Training samples | Planned optimizer steps | Warmup steps |
|---|---|---|---|
| natural | 163,823 | 30,717 | 3,072 |
| class-weighted | 163,823 | 30,717 | 3,072 |
| balanced | 20,694 | 3,882 | 389 |
| size-matched | 20,694 | 3,882 | 389 |

The planned step counts equal the optimizer steps recorded by the original runs. The exact warmup steps of every run are recorded in its `environment.json` (`planned_optimizer_steps`, `warmup_fraction`, `warmup_steps`) and `training_args.json`.

## 5. Unchanged

- Training samples: exactly the sample IDs of the BERTurk and original XLM-RoBERTa runs (assertion before every run).
- Pretrained checkpoint: `FacebookAI/xlm-roberta-base` (revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, as in the original runs).
- Learning rate 2e-5; 3 epochs; weight decay 0.01; maximum length 256; AdamW (Trainer defaults); gradient clipping 1.0; linear decay.
- Physical batch 8 × gradient accumulation 2 (effective 16); fp16 mixed precision.
- Class weights of the weighted condition (computed from the source training partition).
- Checkpoint selection: best Product validation Macro-F1 over the three epochs.
- Every run is initialized independently from the original pretrained model; each run is seeded with its training seed.
- Evaluation code and metrics.

The original training arguments and the new ones differ only in `warmup_steps` (checked by comparing `training_args.json`).

## 6. Training diagnostics (original vs warmup)

For both configurations we compare:

| Diagnostic | Original runs (already recorded) | Warmup runs |
|---|---|---|
| Training loss | every 100 optimizer steps (`train_log.csv`) | same |
| Validation loss and Macro-F1 per epoch | `train_log.csv` | same |
| Positive and negative recall, predicted-class distribution | final checkpoint on validation and test sets | additionally per epoch on the validation set |
| Gradient norm | every 100 optimizer steps (`train_log.csv`) | every optimizer step (`step_diagnostics.csv`) |
| Non-finite gradient norms, skipped optimizer updates (fp16 loss scaling) | non-finite values in the 100-step log only | every optimizer step |
| Learning rate | every 100 steps | every optimizer step |
| Seed-to-seed variability | 3 seeds | 3 seeds |
| AUROC, calibration (Brier, ECE), threshold selected on source validation | from saved probabilities | same |

The additional recording does not change training: the per-epoch class metrics are computed from the validation predictions that are already produced, checkpoint selection still uses Macro-F1, and the step diagnostics only read values computed by the Trainer.

**Limitation:** per-epoch class recall and per-step gradient information cannot be recovered for the original runs; for them the comparison uses the 100-step log and the final checkpoint.

## 7. Evaluation

All warmup models are evaluated, without retraining or tuning, on:
1. the test sets of the four original domains;
2. the clean test subsets of the overlap analysis (and the threshold re-selected on the clean validation set, as for the other architectures);
3. the frozen external validation set V4.1 (46,160 reviews, MD5 `3155c9efbf6087fb05cbdb912f72f980`), at threshold 0.5 and at the threshold selected on the source validation set.

The external evaluation of the original XLM-RoBERTa models is complete (`results/external_evaluation_v4_1/external_metrics_mustafa.csv`).

## 8. Rules

- No further hyperparameter changes. No configuration is selected on target-domain, test or external performance.
- All results are retained and reported, regardless of performance.
- No existing result, notebook output or checkpoint is overwritten; the new runs use new folders (`xlmr_warmup_product_reviews_<condition>_seed<k>`) and new notebooks.
- These are the final additional training experiments, unless a substantial implementation problem is found.

## 9. Implementation and files

| Step | Notebook | Machine |
|---|---|---|
| Training (12 runs) | `notebooks/17_xlmr_warmup_runner.ipynb` (same code as `17_xlmr_runner.ipynb` except the warmup and the additional recording) | Mustafa, RTX 4060 Laptop GPU |
| External V4.1 evaluation | copy of notebook 18 for the warmup runs | Mustafa |
| Clean subsets and clean-validation threshold | `notebooks/14b_overlap_new_architectures.ipynb` (warmup runs added) | Mustafa |
| Three-architecture comparison | `notebooks/19_three_architecture_comparison.ipynb` (warmup runs added as a separate group) | İlke |
| Training diagnostics, original vs warmup | `notebooks/20_xlmr_optimization_diagnostics.ipynb` | İlke |

Software: Python 3.11, PyTorch 2.15 + CUDA 13.2, Transformers 5.23 (recorded per run).
