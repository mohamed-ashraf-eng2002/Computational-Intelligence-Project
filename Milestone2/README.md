# CSE473 Milestone 2: Autoencoder (B.1) and VAE (B.2)

## Folder layout

| Folder | Contents |
|---|---|
| `models/` | shared helpers (`common.py`: data, split, seeds) and the models with their training loops: `autoencoder.py` (conv AE), `vae.py` (VAE), `ae_b1.py` (AE architecture and loss variants) |
| `experiments/` | studies and analysis: `compare.py`, `latent_study.py`, `b1_study.py`, `b2_study.py`, `final_selection.py`, `test_eval.py`, `ae_vae_sampling.py`, `overcomplete_study.py` |
| `checks/` | one check script per stage (`checks.py`, `checks_stage2.py`, `checks_latent.py`, `checks_b1.py`, `checks_b2.py`, `checks_final.py`, `checks_sampling.py`, `checks_overcomplete.py`) and `checks_manifests.py` |
| `results/` | every run (config, history CSV, checkpoints, figures) and the study tables |
| `manifests/` | SHA-256 lists of the results recorded at each stage |
| `report/` | final report (PDF and DOCX) |

All commands below are run from the repository root. Scripts were moved into these folders after the runs; only their import and file paths were updated, so file names
recorded in `results/` refer to the same scripts.

## Data (identical to Milestone 1)

- Fashion-MNIST, downloaded by torchvision into `Milestone2/data/` (git-ignored).
- Split: the saved Milestone 1 file `Milestone1/artifacts/split_seed42.pt` is **read, never regenerated**
  (`common.py` refuses to run if the file is missing or its SHA-256 is not
  `11926da05eb1f97f07516f36e69b86cb67e4dec7b1eaa745881d8ee64e31f5d8`).
  It gives **48,000 training and 12,000 validation** images; the separate **10,000-image test set** is kept apart.
- Pixels divided by 255 (range [0, 1]). No augmentation, no other normalization.
- Model selection uses validation data only. **The test set is not used** in this stage
  (it is loaded only to check its size).

## Baseline autoencoder (`autoencoder.py`)

| Part | Layer | Output shape |
|---|---|---|
| Input | | 1 × 28 × 28 |
| Encoder | Conv 3×3, 32 filters, stride 2, padding 1, ReLU | 32 × 14 × 14 |
| | Conv 3×3, 64 filters, stride 2, padding 1, ReLU | 64 × 7 × 7 |
| | Flatten → Linear 3136 → 16 | **z: 16** |
| Decoder | Linear 16 → 3136, ReLU, reshape | 64 × 7 × 7 |
| | ConvTranspose 3×3, 32 filters, stride 2, padding 1, output padding 1, ReLU | 32 × 14 × 14 |
| | ConvTranspose 3×3, 1 filter, stride 2, padding 1, output padding 1, **sigmoid** | 1 × 28 × 28 |

- **Output activation:** sigmoid, so every output pixel is in (0, 1), the same range as the input pixels.
- **Reconstruction loss:** binary cross-entropy between output and input pixels (input values used as soft
  targets), **summed over the 784 pixels and averaged over the images** (nats per image). The same term will be the
  reconstruction part of the VAE loss, so AE and VAE are directly comparable. Because the targets are grey levels,
  not 0/1, this BCE cannot reach 0. Per-pixel **MSE** is also logged as an easier-to-read measure.
- **Optimizer:** Adam, learning rate 0.001, betas (0.9, 0.999), no weight decay, no learning-rate schedule
  (a standard default; not tuned for this model).
- **Settings:** seed 42 (sets the initial weights and the batch order), batch size 128 (375 updates per epoch),
  30 epochs, deterministic cuDNN, whole dataset on the GPU.
- **Checkpoint:** after every epoch the full training and validation sets are evaluated; the weights with the
  **lowest validation BCE** are saved as `best.pt`.

## Run

From the repository root, with the environment in `.venv/` (see Environment below):

```bash
.venv/bin/python Milestone2/models/autoencoder.py      # baseline: latent 16, seed 42, batch 128, 30 epochs, Adam 1e-3
.venv/bin/python Milestone2/checks/checks.py           # split, shapes, ranges, determinism and run checks
```

Outputs in `Milestone2/results/ae_latent16_seed42/`:

| File | Contents |
|---|---|
| `history.csv` | per epoch: training BCE (running mean during the epoch and end-of-epoch evaluation), training and validation BCE and MSE, time; epoch 0 = untrained model |
| `best.pt` | weights with the lowest validation BCE, with epoch, losses and settings |
| `summary.json` | settings, best/initial/final validation loss, split facts, environment |
| `loss_curve.png` | training and validation reconstruction loss per epoch |
| `reconstructions.png` | 20 fixed validation images (first two of each class) above their reconstructions by `best.pt` |
| `reconstruction_indices.json` | which validation images are shown |
| `checks.json` | results of `checks.py` |

## Baseline results (latent 16, seed 42, measured)

Run on 2026-12-16 with `.venv/bin/python Milestone2/models/autoencoder.py`; full log in `results/ae_latent16_seed42/train.log`.

| Quantity | Value |
|---|---|
| Parameters | 141,073 |
| Validation BCE before training (epoch 0) | 604.30 nats/image |
| Validation BCE after epoch 1 | 232.82 |
| **Best validation BCE** | **212.82 at epoch 30** (the last epoch) |
| Training BCE at epoch 30 (end-of-epoch evaluation) | 212.05 |
| Validation MSE per pixel at the best epoch | 0.01019 |
| Training time per epoch | 0.47 s (mean, GPU) |

- Validation BCE fell in 29 of 30 epochs (it rose once, by 0.02, at epoch 23) and was still falling at epoch 30,
  so the baseline has **not fully converged**; longer training would probably lower it slightly.
- Training and validation loss stay close (gap 0.77 nats/image at epoch 30): no sign of overfitting yet.
- In `reconstructions.png` the outline, size and overall grey level of each item are kept, while fine detail
  (prints, stripes, logos, textures) is blurred or lost.

`checks.py`: all 11 checks passed (split hash and sizes, pixel range, shapes 1×28×28 → 16 → 1×28×28,
output range, bit-identical weights for two seed-42 runs, finite losses, improvement, checkpoint, figures,
test set unused). Details in `results/ae_latent16_seed42/checks.json`.

## Environment

`.venv/` at the repository root (git-ignored), created for Milestone 2 with the same versions as Milestone 1:
Python 3.12.16, torch 2.15.0+cu132, torchvision 0.29.2+cu132 (CUDA 13.2, cuDNN 9.26), numpy 2.5.4,
matplotlib 3.11.2, on an NVIDIA RTX 4050 Laptop GPU.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv/bin/python -r Milestone2/requirements.txt   # pinned versions
```

## Stage 2: extended AE and VAE (latent 16)

The 30-epoch baseline in `results/ae_latent16_seed42/` is kept unchanged (its files' hashes are verified by
`checks_stage2.py`). `autoencoder.py` gained an optional `--patience`; without it the baseline is reproduced exactly
(re-run checked: identical losses and identical `best.pt` weights).

```bash
.venv/bin/python Milestone2/models/autoencoder.py --epochs 80 --patience 10 --out Milestone2/results/ae_latent16_seed42_es80
.venv/bin/python Milestone2/models/vae.py --epochs 80 --patience 10            # -> results/vae_latent16_seed42_es80
.venv/bin/python Milestone2/experiments/compare.py                                  # -> results/comparison_ae_vae
.venv/bin/python Milestone2/checks/checks_stage2.py                            # -> results/checks_stage2.json
```

Both models: seed 42, batch size 128, Adam (lr 0.001), at most 80 epochs, early stopping after 10 epochs without a
new lowest validation objective, same Milestone 1 split, no test data. Each model's checkpoint is chosen by **its own
validation objective**: AE by validation BCE, VAE by validation total (BCE + KL).

**VAE (`vae.py`, 191,265 parameters).** Same convolutional encoder and decoder widths as the AE. The flattened
encoder output (3136) feeds two separate linear heads, **μ** (16) and **log σ²** (16).
Reparameterization: z = μ + σ·ε, ε ~ N(0, I). New images are generated by decoding z ~ N(0, I).
Loss, in **nats per image**:
- **BCE**: binary cross-entropy of the reconstruction from the sampled z, summed over the 784 pixels, mean over
  images (the same term as the AE);
- **KL** = −½ Σⱼ (1 + log σⱼ² − μⱼ² − σⱼ²), summed over the 16 latent dimensions, mean over images;
- **total** = BCE + KL (β = 1).

Evaluation after every epoch, on the full training and validation sets:
- The objective terms use a fixed noise generator, so the validation total is deterministic.
- Reconstruction quality is also measured from z = μ (BCE and per-pixel MSE). These are the numbers compared with
  the AE.
- The number of active latent dimensions is logged, counting a dimension as active when its validation KL is
  above 0.01 nats.

### Measured results (best checkpoints, validation set)

| | AE | VAE |
|---|---|---|
| Epochs run / stopped early | 80 / no | 80 / no |
| Best epoch (own objective) | 78 | 78 |
| Reconstruction BCE (AE output; VAE from z = μ) | **211.16** | 215.45 |
| Per-pixel MSE (same reconstructions) | **0.00953** | 0.01124 |
| VAE: BCE from sampled z / KL / total | not applicable | 221.22 / 16.95 / 238.17 |
| Active latent dimensions | not applicable | 16 of 16 |
| Training values at the best epoch | BCE 210.03, MSE 0.00914 | BCE 220.31 + KL 16.97 = 237.28; z = μ: BCE 214.56, MSE 0.01094 |
| Time per epoch | 0.64 s | 0.83 s |

The VAE total (238.17) is **not** comparable with the AE's BCE (211.16), because it includes KL. On the shared
reconstruction measures the AE is better (BCE 4.29 nats/image lower, MSE 0.00171 lower).

Neither run stopped early. The longest stretch without a new best was 2 epochs for the AE and 5 for the VAE, and
both were still improving slowly at epoch 78. KL stayed between about 16.5 and 18.4 nats/image throughout
(no collapse). The samples from 64 fixed prior draws are varied: their mean pairwise distance is 0.87× that of real
validation images, with no near-duplicates. They are recognizable as tops, shoes, dresses, trousers and bags, but
blurry, and a few are unclear shapes.

Figures:
- `results/ae_latent16_seed42_es80/loss_curve.png`: AE loss curve.
- `results/vae_latent16_seed42_es80/loss_total.png`, `loss_bce.png`, `loss_kl.png`: VAE loss curves.
- `results/comparison_ae_vae/reconstructions_ae_vae.png`: original → AE → VAE (z = μ) for the 20 fixed validation
  images of the baseline figure.
- `results/vae_latent16_seed42_es80/samples/epoch_XXX.png` and `best.png`: VAE sample grids (64 fixed draws) at
  epochs 0, 1, 2, 5, 10, 20, 40, 60, 80 and at the best checkpoint.
- `results/vae_latent16_seed42_es80/samples_evolution.png`: 12 of the same draws across these epochs.

## Stage 3: latent dimensionality (2, 16, 64)

Same split, seed 42, batch 128, Adam 0.001, at most 80 epochs, patience 10; one folder per run
(`results/{ae,vae}_latent{2,16,64}_seed42_es80/`; the latent-16 runs are the Stage 2 runs, unchanged).

```bash
for L in 2 64; do
  .venv/bin/python Milestone2/models/autoencoder.py --latent $L --epochs 80 --patience 10 --out Milestone2/results/ae_latent${L}_seed42_es80
  .venv/bin/python Milestone2/models/vae.py --latent $L --epochs 80 --patience 10
done
.venv/bin/python Milestone2/experiments/latent_study.py        # table and figures -> results/latent_study/
.venv/bin/python Milestone2/checks/checks_latent.py --before <sha256 list of results before this stage>
```

### Validation results (each model's best checkpoint by its own objective)

| Latent | Model | Best epoch | Epochs run (80-epoch cap reached) | Recon BCE | MSE / pixel | VAE: BCE sampled z | VAE: KL | VAE: total | Active dims |
|---|---|---|---|---|---|---|---|---|---|
| 2 | AE | 78 | 80 (yes) | 257.38 | 0.02984 | – | – | – | – |
| 2 | VAE | 79 | 80 (yes) | 255.82 | 0.02900 | 256.71 | 6.57 | 263.28 | 2 of 2 |
| 16 | AE | 78 | 80 (yes) | 211.16 | 0.00953 | – | – | – | – |
| 16 | VAE | 78 | 80 (yes) | 215.45 | 0.01124 | 221.22 | 16.95 | 238.17 | 16 of 16 |
| 64 | AE | 78 | 80 (yes) | 200.59 | 0.00493 | – | – | – | – |
| 64 | VAE | 78 | 80 (yes) | 214.97 | 0.01101 | 221.16 | 17.69 | 238.84 | 24 of 64 |

Recon BCE and MSE are the shared reconstruction measures (VAE decoded from z = μ). The VAE total includes KL and is
not ranked against the AE's BCE. Active dimension = validation KL above 0.01 nats (largest inactive one: 0.006).

- The AE improves steadily with latent size: BCE 257.38 → 211.16 → 200.59 and MSE 0.0298 → 0.0095 → 0.0049. At
  latent 64 visibly more detail survives (e.g. sneaker stripes, sandal straps, bag texture in `recon_latent64.png`).
- The VAE improves from 2 to 16 but hardly from 16 to 64 (BCE 215.45 → 214.97, KL 16.95 → 17.69). At latent 64 only
  24 of 64 dimensions carry information; the other 40 stay at the prior (KL ≤ 0.006 nats each).
- At latent 2 the VAE reconstructs slightly better than the AE on both measures (BCE 255.82 vs 257.38, MSE 0.0290 vs
  0.0298); at 16 and 64 the AE is better.
- 2-D latents (`latent2d_ae.png`, `latent2d_vae_mu.png`): the AE codes spread over a wide, irregular region (first
  axis about −17 to 5); the VAE means lie mostly inside the prior's 2σ circle. In both, footwear (sandal, sneaker,
  ankle boot) and bags form separate regions, while the tops (T-shirt, pullover, coat, shirt, dress) overlap.
  Class labels are used only to colour these plots.
- Collapse check only (`sample_diversity.json`; this does **not** measure sample quality): the mean pairwise distance of
  64 prior samples relative to 64 real validation images is 0.91, 0.87 and 0.80 for latent 2, 16 and 64. Latent 2 has
  5 near-duplicate pairs, plausible because nearby 2-D draws decode to similar images.
- **Every run reached the 80-epoch cap** (best epoch 78 or 79; early stopping never triggered), so all results are for a
  fixed 80-epoch budget rather than for converged models.

`checks_latent.py`: all checks passed: latent sizes (summary, weight shapes, encoder output), split hash, test set
unused, checkpoint reloads reproduce the logged best values, loss reductions (BCE = per-image pixel sum then mean;
KL = per-image sum over latent dimensions then mean; logged total = BCE + KL in all 162 entries per VAE run),
generated images in [0, 1], epoch-cap status logged, and all 50 files from earlier stages byte-identical.

## Stage 4: Part B.1 studies (architecture and reconstruction loss, latent 16)

Seeds 42, 123 and 2026; same split, batch 128, Adam 0.001, at most 80 epochs, patience 10. Each run's best
checkpoint is chosen by its own validation training loss. All runs are compared on the same common metrics over the
full validation set: BCE per image, MSE per pixel and MAE per pixel. Training-loss values of different scales are
never compared with each other. The conv/BCE/seed-42 run is the existing `results/ae_latent16_seed42_es80`: a re-run
with `ae_b1.py` reproduced all 81 history rows and bit-identical `best.pt` weights (`results/b1/reuse_check.json`).
All other runs are in `results/b1/ae_<arch>_<loss>_latent16_seed<S>_es80/`.

```bash
.venv/bin/python Milestone2/models/ae_b1.py --arch {conv|mlp|deepconv} --loss {bce|mse|l1} --seed {42|123|2026} --epochs 80 --patience 10
.venv/bin/python Milestone2/experiments/b1_study.py     # tables + separate figures -> results/b1/study/
.venv/bin/python Milestone2/checks/checks_b1.py --before <sha256 list of results before this stage>
```

Architectures (`ae_b1.py`):

- **conv:** the existing model.
- **fully connected:** 784→256→128→16, mirrored.
- **deeper conv:** conv plus one stride-1 3×3 convolution after each down- and up-sampling stage.

### Architecture comparison (all trained with BCE; mean ± std over 3 seeds)

| Model | Parameters | Best epoch | Epochs trained | Time/epoch (s) | Val BCE | Val MSE/pixel | Val MAE/pixel |
|---|---|---|---|---|---|---|---|
| conv | 141,073 | 79.3 ± 1.2 | 80 (cap, 3/3) | 0.563 ± 0.069 | 211.05 ± 0.10 | 0.00948 ± 0.00005 | 0.04693 ± 0.00020 |
| fully connected | 472,608 | 78.3 ± 2.1 | 80 (cap, 3/3) | 0.458 ± 0.036 | 213.07 ± 0.28 | 0.01017 ± 0.00011 | 0.05018 ± 0.00042 |
| deeper conv | 233,425 | 78.3 ± 1.5 | 80 (cap, 3/3) | 0.993 ± 0.017 | **208.53 ± 0.09** | **0.00854 ± 0.00004** | **0.04360 ± 0.00024** |

### Reconstruction-loss comparison (conv architecture; mean ± std over 3 seeds)

| Training loss | Parameters | Best epoch | Epochs trained | Time/epoch (s) | Val BCE | Val MSE/pixel | Val MAE/pixel |
|---|---|---|---|---|---|---|---|
| BCE | 141,073 | 79.3 ± 1.2 | 80 (cap, 3/3) | 0.563 ± 0.069 | **211.05 ± 0.10** | 0.00948 ± 0.00005 | 0.04693 ± 0.00020 |
| MSE | 141,073 | 79.3 ± 1.2 | 80 (cap, 3/3) | 0.505 ± 0.026 | 213.52 ± 0.20 | **0.00935 ± 0.00005** | 0.04664 ± 0.00021 |
| L1 | 141,073 | 80.0 ± 0.0 | 80 (cap, 3/3) | 0.510 ± 0.006 | 225.38 ± 0.96 | 0.01010 ± 0.00005 | **0.04445 ± 0.00024** |

Per-run values: `results/b1/study/b1_runs.csv`. Time per epoch is wall-clock training time only, on one RTX 4050.
The seed-42 conv/BCE value (0.643 s) comes from the earlier Stage 2 session, which explains most of that row's spread.

### What the data supports

- **Architecture.** Under this 80-epoch budget the deeper conv AE has the lowest BCE, MSE and MAE for every seed. The
  gaps between models are much larger than the seed-to-seed spread. The fully connected AE is the worst on all three
  metrics, although it has 3.3× the parameters of the conv AE. So parameter count alone does not explain the ranking;
  the convolutional structure matters here. The deeper conv AE, however, has 1.65× the conv AE's parameters, so its
  gain cannot be attributed to depth alone rather than to extra capacity; a parameter-matched control would be
  needed. It also costs about 1.8× the time per epoch.
- **Reconstruction loss.**
  - **Own metric:** each loss gives the lowest value on its own metric (BCE→BCE, MSE→MSE, L1→MAE), as expected.
  - **MSE vs BCE:** MSE training gives slightly lower MSE and MAE than BCE training in all 3 seed pairs. The gap is
    small (MSE 0.00935 vs 0.00948).
  - **L1:** L1 training has the lowest MAE but clearly the worst BCE and MSE. Its per-class MSE is highest for every
    class, most of all for sandals and bags.
  - **Overall:** BCE and MSE training are close on the shared metrics; L1 trades squared error for absolute error.
- **Reconstructions** (`arch_reconstructions.png`, `loss_reconstructions.png`; the same 20 validation images): all
  models blur fine texture such as prints, stripes and the sandal straps. Differences are small by eye. The fully
  connected AE shows slight grainy artefacts in flat regions; L1 outputs look flatter and smoother.
- **80-epoch limit.** All 15 runs reached the cap (best epoch 76–80), and the validation curves are still slowly
  decreasing at epoch 80, so no model has converged. The rankings hold for this fixed budget only. Models that learn
  more slowly per epoch (the fully connected AE starts highest) could narrow the gap with longer training. The
  learning rate was not tuned per architecture or per loss.

Figures in `results/b1/study/` (one graph per file):

- `{arch,loss}_val_{bce,mse,mae}.png`: bar charts.
- `{arch,loss}_curve_val_{bce,mse}.png`: validation curves.
- `{arch,loss}_per_class_mse.png`: per-class MSE.
- `{arch,loss}_reconstructions.png`: reconstructions of the fixed images.

`checks_b1.py`: all checks passed:

- split hash, for the split file and in every run summary;
- all 15 run directories complete, with settings that match the study;
- checkpoint reloads that reproduce the logged best epoch and its BCE, MSE and MAE;
- common metrics and training-loss reductions that match explicit float64 per-pixel sums;
- test set unused;
- all 141 files from earlier stages byte-identical.

## Stage 5: Part B.2 – KL weight and three-seed latent-size table

`vae.py` has a new `--beta` option, default 1.0. The objective is BCE + β·KL. β = 1 is the standard VAE; β = 0.5
and β = 2 are KL-weight experiments. Re-running β = 1, seed 42 with the changed script reproduced the existing run
exactly: weights, samples, per-dimension KL and all loss columns match, and only the wall-clock `epoch_time_s`
column differs. The Part B.1 conv/BCE runs at seeds 123 and 2026 are reproduced exactly by `autoencoder.py`, so
they serve as the AE latent-16 runs (`results/b2/reuse_check.json`).

```bash
.venv/bin/python Milestone2/models/vae.py --latent 16 --beta {0.5|2} --seed {42|123|2026}     # -> results/b2/vae_latent16_beta<B>_seed<S>_es80
.venv/bin/python Milestone2/models/vae.py --latent {2|16|64} --seed {123|2026}                # -> results/vae_latent<L>_seed<S>_es80
.venv/bin/python Milestone2/models/autoencoder.py --latent {2|64} --seed {123|2026} --epochs 80 --patience 10 --out Milestone2/results/ae_latent<L>_seed<S>_es80
.venv/bin/python Milestone2/experiments/b2_study.py        # -> results/b2/beta_study/, results/latent_study/three_seeds/
.venv/bin/python Milestone2/checks/checks_b2.py --before <sha256 list of results before this stage>
```

All runs: same split, BCE reconstruction term, Adam 0.001, batch 128, at most 80 epochs, patience 10. Each run's
checkpoint is chosen by its own validation objective. Values are mean ± std over seeds 42, 123 and 2026.

### KL weight β (latent 16)

| KL weight | Best epoch | Epochs (cap) | Recon BCE, z = μ | Recon BCE, sampled z | MSE/pixel | KL (unweighted) | β·KL | Own objective* | Active dims |
|---|---|---|---|---|---|---|---|---|---|
| β = 0.5 (KL-weight experiment) | 79.7 ± 0.6 | 80 (3/3) | **212.42 ± 0.08** | **216.10 ± 0.18** | **0.00999 ± 0.00004** | 24.28 ± 0.31 | 12.14 ± 0.15 | 228.24 ± 0.03 | 16/16/16 |
| β = 1 (standard VAE) | 77.7 ± 1.5 | 80 (3/3) | 215.30 ± 0.15 | 220.87 ± 0.35 | 0.01119 ± 0.00005 | 17.19 ± 0.24 | 17.19 ± 0.24 | 238.06 ± 0.11 | 16/16/16 |
| β = 2 (KL-weight experiment) | 77.7 ± 2.3 | 80 (3/3) | 221.67 ± 0.13 | 229.46 ± 0.22 | 0.01393 ± 0.00005 | 10.91 ± 0.25 | 21.83 ± 0.50 | 251.29 ± 0.32 | 15/15/14 |

\*BCE + β·KL with each row's own β. This is a different quantity in each row and is not compared across rows.

- **Holds in all three seeds (paired by seed):** a larger β gives a lower unweighted KL and worse reconstruction on every shared measure. The ordering β 0.5 < 1 < 2 holds for BCE from z = μ, BCE from sampled z and MSE, and the KL ordering is the reverse. β = 2 leaves 1–2 of the 16 dimensions inactive in every seed; β ≤ 1 keeps all 16 active.
- **Collapse check only** (spread ratio of 64 fixed prior samples relative to real images; `beta_runs.csv`): 0.846 ± 0.021, 0.850 ± 0.019 and 0.856 ± 0.012 for β = 0.5, 1 and 2, with no near-duplicate pairs in any run. None of the models has collapsed. The differences between β values are within the seed spread, so this measure does not separate them, and it says nothing about sample quality.
- **Qualitative only** (seed-42 grids `beta{0.5,1,2}_samples.png`, same 64 prior draws):
  - β = 0.5 samples show more varied shapes and contrast, but more of them are malformed or fragmented.
  - β = 2 samples look smoother and more uniform but blurrier, with many plain top-like shapes.
  - β = 1 sits between the two.

  The reconstructions follow the metrics: β = 2 blurs most, for example the sandal straps and the sneaker. These visual judgements come from one seed and are not measured.

### Latent size, three seeds (AE and standard VAE)

| Latent | Model | Best epoch | Epochs (cap) | Recon BCE (VAE: z = μ) | MSE/pixel | VAE: KL | VAE: total | Active dims |
|---|---|---|---|---|---|---|---|---|
| 2 | AE | 74.7 ± 3.5 | 80 (3/3) | 256.84 ± 0.89 | 0.02955 ± 0.00047 | – | – | – |
| 2 | VAE | 73.3 ± 6.7 | 78.7 ± 2.3 (2/3) | 256.15 ± 0.85 | 0.02917 ± 0.00042 | 6.52 ± 0.10 | 263.61 ± 0.83 | 2/2/2 |
| 16 | AE | 79.3 ± 1.2 | 80 (3/3) | 211.05 ± 0.10 | 0.00948 ± 0.00005 | – | – | – |
| 16 | VAE | 77.7 ± 1.5 | 80 (3/3) | 215.30 ± 0.15 | 0.01119 ± 0.00005 | 17.19 ± 0.24 | 238.06 ± 0.11 | 16/16/16 |
| 64 | AE | 79.0 ± 1.0 | 80 (3/3) | 200.59 ± 0.07 | 0.00493 ± 0.00002 | – | – | – |
| 64 | VAE | 78.3 ± 1.5 | 80 (3/3) | 215.11 ± 0.34 | 0.01107 ± 0.00012 | 17.55 ± 0.14 | 238.85 ± 0.37 | 24/24/24 |

The only run that stopped early is the latent-2 VAE at seed 123: best epoch 66, stopped at epoch 76.

- **Holds in all three seeds:**
  - AE reconstruction improves from 2 to 16 to 64.
  - The VAE improves from 2 to 16.
  - The AE beats the VAE on BCE and MSE at latent 16 and 64.
  - The VAE beats the AE at latent 2. The gap is small (about 0.7 nats) but its sign is the same in every seed.
  - The latent-64 VAE uses exactly 24 of its 64 dimensions in every seed.
- **Does not hold across seeds:** whether the VAE improves from latent 16 to latent 64. The means differ by 0.2 nats, which is within the seed spread.
- The seed-42 2-D latent plots in `results/latent_study/` are kept unchanged.

Figures (one graph per file):

- `results/b2/beta_study/`:
  - `beta_{val_bce_mean_z,val_bce_sampled_z,val_mse_mean_z,val_kl,active_dims,sample_spread_ratio}.png`
  - `beta_curve_{val_kl,val_bce_mean_z}.png`
  - `beta{0.5,1,2}_reconstructions.png` and `beta{0.5,1,2}_samples.png`
- `results/latent_study/three_seeds/`:
  - `latent_val_{recon_bce,mse_per_pixel}.png`
  - `latent_vae_{val_kl,active_dims}.png`

`checks_b2.py`: all 46 checks passed.

- Split hash in the split file and in every summary; test set unused.
- Settings of all 15 VAE runs and 9 AE runs (latent, seed, batch, lr, cap, patience, β).
- Result counts: 9 β-study runs and 18 latent-table runs, each exactly once.
- Checkpoint reloads reproduce the logged best rows.
- Objective = BCE + β·KL in every logged row.
- BCE, KL, β-weighting and MSE reductions match explicit float64 computation.
- Generated images lie in [0, 1].
- Reuse records are present.
- All 217 files from earlier stages are byte-identical.

## Stage 6: frozen selection and one-time test evaluation

1. `final_selection.py` wrote `results/final/selection_record.{json,md}` on 2026-12-22, from validation results
   only and before any test image was evaluated. The record holds the three frozen configurations, the 9
   checkpoint paths (seeds 42, 123, 2026), their sha256 hashes and the selection reasons. Its own sha256 is
   `bd9e62b7…`, which `test_eval.py` checks before it runs.
   - matched AE: conv AE, latent 16, BCE.
   - matched VAE: same conv widths, latent 16, β = 1.
   - higher-reconstruction AE: conv AE, latent 64.
2. `test_eval.py` evaluated each frozen checkpoint once on the 10,000 test images. It loads each model from bytes
   whose hash matches the record, and refuses to run again.
   Output: `results/final/test_results_per_seed.csv`, `test_results.json`, `test_summary.md`.
3. `checks_final.py` passed all checks:
   - the record is unchanged and was written before the test evaluation;
   - exactly the frozen checkpoints were read;
   - the metric definitions reproduce the logged validation values and an independent float64 implementation;
   - there is no training code in the evaluation;
   - all 633 earlier result files are byte-identical.

| Test set (mean ± std, 3 seeds) | Recon BCE | MSE/pixel | MAE/pixel |
|---|---|---|---|
| Matched: conv AE, latent 16 | 212.65 ± 0.10 | 0.00958 ± 0.00005 | 0.04737 ± 0.00020 |
| Matched: conv VAE, latent 16, β = 1 (z = μ) | 216.92 ± 0.15 | 0.01130 ± 0.00005 | 0.05350 ± 0.00034 |
| Separate: conv AE, latent 64 | 202.20 ± 0.08 | 0.00503 ± 0.00003 | 0.03287 ± 0.00013 |

VAE objective terms (sampled z, noise seed 1234): BCE 222.45 ± 0.37, KL 17.18 ± 0.24, BCE + KL 239.64 ± 0.13.
These results apply to the tested settings and the 80-epoch maximum. No model is claimed to have converged, and
the test results were not used to change any selection.

## Stage 7: AE vs VAE generated samples (latent 16, seed 42; no retraining)

```
.venv/bin/python Milestone2/experiments/ae_vae_sampling.py     # -> results/sampling_ae_vae/ (refuses to overwrite)
.venv/bin/python Milestone2/checks/checks_sampling.py     # -> results/sampling_ae_vae/checks_sampling.json
```

- Uses the frozen `ae16` and `vae16` seed-42 checkpoints (sha256 checked against `results/final/selection_record.json`).
- AE: encodes the 48,000 training images only, fits a full-covariance Gaussian N(m, C) (float64, unbiased) and decodes
  z = m + L eps (C = L L^T). Pre-set rule: add 1e-6 * trace(C)/16 * I only if Cholesky fails — it did not (jitter 0;
  eigenvalues of C 0.345 to 37.0).
- VAE: decodes z = eps, draws from its training prior N(0, I).
- eps = the 64 x 16 seed-2026 draw (`vae.SAMPLE_SEED`), shared by both models; CPU, deterministic.
- Checks (21, all passed): training-only fit, independent NumPy re-fit, finite codes and pixels in [0, 1], byte-identical
  regeneration, VAE samples equal the stored seed-42 VAE samples up to GPU float noise, earlier/test results unchanged.
- The test set is not used.

Report: `report/CSE473_Milestone2_Report_v5.pdf` (editable `.docx` alongside).

## Stage 8: undercomplete versus overcomplete AE (validation only; added after the test evaluation)

The brief asks for "undercomplete versus larger latent representations". Latent sizes 2, 16 and 64 are all
undercomplete (smaller than the 784 pixels), so a conv AE with an **overcomplete** code (L = 1024) was added, with the
same recipe as every other run. It does not change the frozen selection or the test results, and the test set is not used.

```
for s in 42 123 2026; do
  .venv/bin/python Milestone2/models/autoencoder.py --latent 1024 --seed $s --epochs 80 --patience 10 \
      --out Milestone2/results/overcomplete/ae_latent1024_seed${s}_es80
done
.venv/bin/python Milestone2/experiments/overcomplete_study.py   # -> results/overcomplete/study/ (refuses to overwrite)
.venv/bin/python Milestone2/checks/checks_overcomplete.py       # -> results/overcomplete/study/checks_overcomplete.json
```

| Latent L | Type | Parameters | BCE / image | MSE / pixel | Noise MSE / pixel | Components for 99 % code variance |
|---|---|---|---|---|---|---|
| 2 | undercomplete | 53,251 | 256.84 ± 0.89 | 0.02955 ± 0.00047 | 0.1583 ± 0.0083 | 2/2/2 |
| 16 | undercomplete | 141,073 | 211.05 ± 0.10 | 0.00948 ± 0.00005 | 0.1035 ± 0.0005 | 15/15/15 |
| 64 | undercomplete | 442,177 | 200.59 ± 0.07 | 0.00493 ± 0.00002 | 0.0992 ± 0.0013 | 59/59/59 |
| 1024 | overcomplete | 6,464,257 | 190.04 ± 0.11 | 0.00047 ± 0.00002 | 0.0354 ± 0.0015 | 541/565/560 |

Validation set, mean ± std over seeds 42/123/2026 (full table: `results/overcomplete/study/overcomplete_table.md`).
Noise MSE: 1,000 uniform-noise images (seed 0); outputting 0.5 everywhere gives 0.0833.

- The overcomplete AE reconstructs validation images best (lower BCE than L = 64 in every seed) and keeps fine textures.
- It also reproduces random noise (0.0354), while the undercomplete AEs turn noise into clothing-like shapes (about
  0.10, worse than a constant grey image): without a bottleneck the AE moves towards copying its input.
- Its codes need 541–565 principal components for 99 % of their variance, so not all 1024 values are used independently.
- Checks (all passed): results from `manifests/results_snapshot_5_before_overcomplete.sha256` unchanged and additions only
  under `results/overcomplete/`; earlier manifests verify; settings, parameter count, checkpoint reloads; table, noise MSE
  (float64) and component count (NumPy) recomputed independently; test set unused. The study files are listed in
  `manifests/overcomplete_study.sha256`.

## Reproducing the checks (from the repository root)

Fashion-MNIST is downloaded automatically into `Milestone2/data/` (git-ignored). The fixed split is read from
`Milestone1/artifacts/split_seed42.pt` (tracked). Training is not needed to run the checks: all runs,
checkpoints and CSVs are in `Milestone2/results/`.

```bash
# 1. results unchanged since each recorded snapshot (manifests/*.sha256; a missing manifest fails)
.venv/bin/python Milestone2/checks/checks_manifests.py
# 2. AE/VAE sampling stage (regenerates the samples in a temporary folder and compares bytes)
.venv/bin/python Milestone2/checks/checks_sampling.py
# 3. overcomplete study (rewrites its own JSON report with identical content)
.venv/bin/python Milestone2/checks/checks_overcomplete.py
# 4. stage checks. NOTE: each one rewrites its own JSON report inside results/, which the manifests cover;
#    run them on a copy of the repository if results/ must stay byte-identical.
.venv/bin/python Milestone2/checks/checks.py
.venv/bin/python Milestone2/checks/checks_stage2.py
.venv/bin/python Milestone2/checks/checks_latent.py --before Milestone2/manifests/results_snapshot_1_2026-12-22T0010.sha256
.venv/bin/python Milestone2/checks/checks_b1.py     --before Milestone2/manifests/results_snapshot_2_before_b1.sha256
.venv/bin/python Milestone2/checks/checks_b2.py     --before Milestone2/manifests/results_snapshot_3_before_b2.sha256
.venv/bin/python Milestone2/checks/checks_final.py  # default --before: manifests/results_snapshot_4_before_test.sha256
```

Expected results: every check passes. `checks_final.py` verifies the 633 files of
`manifests/results_snapshot_4_before_test.sha256` and the selection record against
`manifests/selection_record_at_freeze.sha256`, and accepts additions outside `results/final` only for the 8 documented
files of the later sampling stage (`results/sampling_ae_vae/`, hashes checked against its `run_info.json`) and for the
files of the overcomplete study (`results/overcomplete/`, hashes checked against `manifests/overcomplete_study.sha256`). In `checks_latent.py` and `checks_b1.py` the reduction self-tests
use an unseeded random model, so the numbers in their detail text change between runs while the checks still pass.

Re-training a run (not needed for the checks), for example:
`.venv/bin/python Milestone2/models/vae.py --latent 16 --seed 42 --epochs 80 --patience 10 --out /tmp/vae_rerun`
(always give a new `--out` folder so the recorded results are not overwritten; see the stage sections above).
