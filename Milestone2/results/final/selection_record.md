# Final selection record (2026-12-22)

Basis: validation results only (12,000-image validation split); no test image has been evaluated by any model.

Split sha256: `11926da05eb1f97f07516f36e69b86cb67e4dec7b1eaa745881d8ee64e31f5d8`. Seeds: 42, 123, 2026. Adam lr 0.001, batch 128, at most 80 epochs, patience 10; checkpoint = lowest validation value of each run's own objective.

## matched-comparison AE (`ae16`)

- Model: ConvAutoencoder (Conv 32/64 stride 2 -> Linear 3136->16; mirrored decoder, sigmoid)
- Loss: BCE summed over 784 pixels, mean over images
- Reason: Standard convolutional AE at the same latent size and widths as the VAE, so the AE/VAE comparison differs only in the probabilistic encoder and the KL term.

| Seed | Checkpoint | sha256 (best.pt) | Best epoch | Epochs run |
|---|---|---|---|---|
| 42 | `results/ae_latent16_seed42_es80/best.pt` | `b0635dd986fa078f86215e479826f77a1454023d944c4f44aaef07a6aa7e561c` | 78 | 80 |
| 123 | `results/b1/ae_conv_bce_latent16_seed123_es80/best.pt` | `fcefe421e8e73b953f1efd8e51991d850735f4dcfad6f7c5c910720c22732512` | 80 | 80 |
| 2026 | `results/b1/ae_conv_bce_latent16_seed2026_es80/best.pt` | `f893ef3c35783c56ff2df455035b510945fc5080ecfdc24b1baf220ff2b5e404` | 80 | 80 |

## matched-comparison VAE (`vae16`)

- Model: ConvVAE (same conv widths; separate mu / logvar heads 3136->16; same decoder)
- Loss: BCE + 1.0 * KL (negative ELBO)
- Reason: Latent 16 rather than 64: latent 64 gave no consistent validation reconstruction gain across seeds (recon BCE from mu 215.30 ± 0.15 at 16 vs 215.11 ± 0.34 at 64; lower at 64 in 2/3 seeds) and used only [24, 24, 24] of 64 dimensions. beta = 1 is the standard VAE; beta 0.5 and 2 remain KL-weight experiments.

| Seed | Checkpoint | sha256 (best.pt) | Best epoch | Epochs run |
|---|---|---|---|---|
| 42 | `results/vae_latent16_seed42_es80/best.pt` | `b9362a45971bc764016c3c193638818b22d3bafa41ae5157c2833bf6f3248841` | 78 | 80 |
| 123 | `results/vae_latent16_seed123_es80/best.pt` | `6cd1c416ff926aaab3293f5ffabcb9bd3649f65474f482249ceecad113759777` | 79 | 80 |
| 2026 | `results/vae_latent16_seed2026_es80/best.pt` | `0909386d601cdc29f0c8b45f37d2d54d92f9b0e797a5c8774c5190b362c28002` | 76 | 80 |

## higher-reconstruction AE (`ae64`)

- Model: ConvAutoencoder, latent 64
- Loss: BCE summed over 784 pixels, mean over images
- Reason: Lowest validation reconstruction BCE among the AE latent-size runs (200.59 ± 0.07 at 64 vs 211.05 ± 0.10 at 16 and 256.84 ± 0.89 at 2). Reported separately from the matched latent-16 comparison.

| Seed | Checkpoint | sha256 (best.pt) | Best epoch | Epochs run |
|---|---|---|---|---|
| 42 | `results/ae_latent64_seed42_es80/best.pt` | `63e9566fe9763a856223de5bc94ad300e44e16b5a0ad6c03d9304757c0e8fb87` | 78 | 80 |
| 123 | `results/ae_latent64_seed123_es80/best.pt` | `7882150613d6f0c77032115bc1d9f69a8559ea721b0be190532fcfbd93503920` | 79 | 80 |
| 2026 | `results/ae_latent64_seed2026_es80/best.pt` | `de6fb5e2441ba497fff56d4b5e7b05fc509d19d1b3fdc4c6cddafe5ce68e43b3` | 80 | 80 |

Not selected: β = 0.5 and β = 2 VAEs (KL-weight experiments) and all other study runs.

Each frozen checkpoint is evaluated exactly once on the 10,000-image test set with test_eval.py; no training or change of selection afterwards.
