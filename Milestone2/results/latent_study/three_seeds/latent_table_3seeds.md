| Latent | Model | Best epoch | Epochs trained | Recon BCE (VAE: z = μ) | MSE/pixel | VAE: BCE sampled z | VAE: KL | VAE: total BCE + KL | Active dims | Spread ratio (collapse check) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | AE | 74.7 ± 3.5 | 80.0 ± 0.0 (cap 3/3) | 256.84 ± 0.89 | 0.02955 ± 0.00047 | – | – | – | – | – |
| 2 | VAE | 73.3 ± 6.7 | 78.7 ± 2.3 (cap 2/3) | 256.15 ± 0.85 | 0.02917 ± 0.00042 | 257.09 ± 0.76 | 6.52 ± 0.10 | 263.61 ± 0.83 | 2.0 ± 0.0 (2/2/2) | 0.910 ± 0.014 |
| 16 | AE | 79.3 ± 1.2 | 80.0 ± 0.0 (cap 3/3) | 211.05 ± 0.10 | 0.00948 ± 0.00005 | – | – | – | – | – |
| 16 | VAE | 77.7 ± 1.5 | 80.0 ± 0.0 (cap 3/3) | 215.30 ± 0.15 | 0.01119 ± 0.00005 | 220.87 ± 0.35 | 17.19 ± 0.24 | 238.06 ± 0.11 | 16.0 ± 0.0 (16/16/16) | 0.850 ± 0.019 |
| 64 | AE | 79.0 ± 1.0 | 80.0 ± 0.0 (cap 3/3) | 200.59 ± 0.07 | 0.00493 ± 0.00002 | – | – | – | – | – |
| 64 | VAE | 78.3 ± 1.5 | 80.0 ± 0.0 (cap 3/3) | 215.11 ± 0.34 | 0.01107 ± 0.00012 | 221.30 ± 0.45 | 17.55 ± 0.14 | 238.85 ± 0.37 | 24.0 ± 0.0 (24/24/24) | 0.798 ± 0.020 |

Mean ± sample std over seeds 42, 123, 2026 (validation set; each model's best checkpoint by its own objective). Recon BCE and MSE are the shared measures; the VAE total includes KL and is not ranked against the AE's BCE. Active dims per seed in brackets (42/123/2026).

Seed-by-seed orderings (paired by seed):

- latent 2, val_recon_bce: {'AE < VAE in all seeds': False, 'VAE < AE in all seeds': True}
- latent 2, val_mse_per_pixel: {'AE < VAE in all seeds': False, 'VAE < AE in all seeds': True}
- latent 16, val_recon_bce: {'AE < VAE in all seeds': True, 'VAE < AE in all seeds': False}
- latent 16, val_mse_per_pixel: {'AE < VAE in all seeds': True, 'VAE < AE in all seeds': False}
- latent 64, val_recon_bce: {'AE < VAE in all seeds': True, 'VAE < AE in all seeds': False}
- latent 64, val_mse_per_pixel: {'AE < VAE in all seeds': True, 'VAE < AE in all seeds': False}
- AE, val_recon_bce: latent 16 < latent 2 in all seeds: True
- AE, val_recon_bce: latent 64 < latent 16 in all seeds: True
- AE, val_mse_per_pixel: latent 16 < latent 2 in all seeds: True
- AE, val_mse_per_pixel: latent 64 < latent 16 in all seeds: True
- VAE, val_recon_bce: latent 16 < latent 2 in all seeds: True
- VAE, val_recon_bce: latent 64 < latent 16 in all seeds: False
- VAE, val_mse_per_pixel: latent 16 < latent 2 in all seeds: True
- VAE, val_mse_per_pixel: latent 64 < latent 16 in all seeds: False
