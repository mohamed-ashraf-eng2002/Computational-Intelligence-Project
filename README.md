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
