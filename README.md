# CSE473 Computational Intelligence Project

## Milestone 1: Optimization algorithms

This project compares SGD, Momentum, Nesterov, Adagrad, RMSProp, and Adam on the same Fashion-MNIST convolutional network. It includes the results of 110 runs.

- `Milestone1/phase1.py`: dataset, network, optimizers, and experiments
- `Milestone1/make_plots.py`: plots from the saved results
- `Milestone1/analyze.py`: checks and analysis of the runs
- `Milestone1/confusion_matrix.py`: test-set confusion matrices, precision, recall and F1 of the 18 final models (added after the submission)
- `Milestone1/results/`: per-run CSVs and study summaries; `results/confusion/` holds the confusion-matrix results
- `Milestone1/artifacts/`: saved split, initial weights, and learning rates
- `Milestone1/report/`: milestone report ([`CSE473_Milestone1_Phase1_Report_v6.pdf`](Milestone1/report/CSE473_Milestone1_Phase1_Report_v6.pdf), editable [`.docx`](Milestone1/report/CSE473_Milestone1_Phase1_Report_v6.docx))

To run the scripts, use an environment with PyTorch and torchvision; plotting also needs pandas and matplotlib. Fashion-MNIST downloads automatically into `Milestone1/data/`. Existing completed runs are skipped by `phase1.py`.

### Confusion matrices (added after the submission)

The final weights were not saved during the study, so `confusion_matrix.py` trains the 18 main-comparison models
(6 optimizers × seeds 42/123/2026, 30 epochs) again with the same code, starting weights, split and batch order. Every
replayed run is checked against its recorded history (`results/main/*.csv`, all 30 epochs) and test accuracy
(`results/main/summary.csv`); all 18 match (largest difference 5e-6, the CSV rounding). Nothing is tuned or reselected.

```
.venv/bin/python Milestone1/confusion_matrix.py   # about 13 minutes on an RTX 4050 -> Milestone1/results/confusion/
```

| Optimizer | Test accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
|---|---|---|---|---|
| SGD | 90.22 ± 0.29 | 90.49 ± 0.09 | 90.22 ± 0.29 | 90.29 ± 0.24 |
| SGD + Momentum | 90.80 ± 0.07 | 90.84 ± 0.07 | 90.80 ± 0.07 | 90.76 ± 0.04 |
| Nesterov | 90.51 ± 0.02 | 90.61 ± 0.12 | 90.51 ± 0.02 | 90.50 ± 0.05 |
| Adagrad | 84.97 ± 3.53 | 85.26 ± 3.43 | 84.97 ± 3.53 | 84.79 ± 3.69 |
| RMSProp | 90.06 ± 0.04 | 90.26 ± 0.19 | 90.06 ± 0.04 | 90.10 ± 0.10 |
| Adam | 90.04 ± 0.22 | 90.10 ± 0.20 | 90.04 ± 0.22 | 90.03 ± 0.23 |

Mean ± std over the 3 seeds (Fashion-MNIST test set, 10,000 images, 1,000 per class). Shirt is the hardest class for
every optimizer (F1 0.72–0.73 for the five good ones); most errors are Shirt ↔ T-shirt/top, Pullover ↔ Coat and
Ankle boot ↔ Sneaker. Outputs: `confusion_results.json` (matrices and per-class metrics of every run, match check),
`metrics_tables.md`, `overall_metrics.csv`, `per_class_metrics.csv`, `test_predictions.npz` and three figures. The report (v6)
includes these results in Section 3.11 (Table 11, Figure 10, Table 12) and the script in Appendix A.4.

## Milestone 2: Autoencoders and variational autoencoders (Phase Two, Part B)

A convolutional autoencoder (AE) and variational autoencoder (VAE) on the same Fashion-MNIST split, with three seeds
and at most 80 epochs per run: latent size (2, 16, 64), encoder/decoder architecture, reconstruction loss, the KL weight
β, sampling from the VAE prior, and a post-hoc Gaussian sampler for the AE. Three configurations were frozen on
validation results before a single test-set evaluation.

- Final report: [`Milestone2/report/CSE473_Milestone2_Report_v5.pdf`](Milestone2/report/CSE473_Milestone2_Report_v5.pdf)
  (editable [`.docx`](Milestone2/report/CSE473_Milestone2_Report_v5.docx))
- Methods and code: [`Milestone2/README.md`](Milestone2/README.md) (stage-by-stage description), models and training in
  [`Milestone2/models/`](Milestone2/models/), experiments and sampling in [`Milestone2/experiments/`](Milestone2/experiments/),
  checks in [`Milestone2/checks/`](Milestone2/checks/)
- Results: [`Milestone2/results/`](Milestone2/results/) (per-run CSVs, checkpoints and figures). Summary tables:
  [architecture and loss](Milestone2/results/b1/study/b1_tables.md),
  [latent size](Milestone2/results/latent_study/three_seeds/latent_table_3seeds.md),
  [KL weight](Milestone2/results/b2/beta_study/beta_table.md),
  [frozen selection](Milestone2/results/final/selection_record.md),
  [test results](Milestone2/results/final/test_summary.md)
- Reproduction and checks: [Milestone 2 README, "Reproducing the checks"](Milestone2/README.md#reproducing-the-checks-from-the-repository-root);
  dependencies in [`Milestone2/requirements.txt`](Milestone2/requirements.txt); result hashes in
  [`Milestone2/manifests/`](Milestone2/manifests/)
