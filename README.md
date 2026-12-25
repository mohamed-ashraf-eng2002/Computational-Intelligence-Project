# CSE473 Computational Intelligence Project

## Milestone 1: Optimization algorithms

This project compares SGD, Momentum, Nesterov, Adagrad, RMSProp, and Adam on the same Fashion-MNIST convolutional network. It includes the results of 110 runs.

- `Milestone1/phase1.py`: dataset, network, optimizers, and experiments
- `Milestone1/make_plots.py`: plots from the saved results
- `Milestone1/analyze.py`: checks and analysis of the runs
- `Milestone1/results/`: per-run CSVs and study summaries
- `Milestone1/artifacts/`: saved split, initial weights, and learning rates
- `Milestone1/report/`: milestone report

To run the scripts, use an environment with PyTorch and torchvision; plotting also needs pandas and matplotlib. Fashion-MNIST downloads automatically into `Milestone1/data/`. Existing completed runs are skipped by `phase1.py`.

## Milestone 2: Autoencoders and variational autoencoders (Phase Two, Part B)

A convolutional autoencoder (AE) and variational autoencoder (VAE) on the same Fashion-MNIST split, with three seeds
and at most 80 epochs per run: latent size (2, 16, 64), encoder/decoder architecture, reconstruction loss, the KL weight
β, sampling from the VAE prior, and a post-hoc Gaussian sampler for the AE. Three configurations were frozen on
validation results before a single test-set evaluation.

- Final report: [`Milestone2/report/CSE473_Milestone2_Report_v3.pdf`](Milestone2/report/CSE473_Milestone2_Report_v3.pdf)
  (editable [`.docx`](Milestone2/report/CSE473_Milestone2_Report_v3.docx))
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
