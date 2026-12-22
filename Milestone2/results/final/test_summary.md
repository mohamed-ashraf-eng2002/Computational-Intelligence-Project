# Test-set results of the frozen checkpoints (2026-12-22)

10,000 test images; each frozen checkpoint evaluated once; mean ± sample std over seeds 42, 123, 2026. Results apply to these settings and the 80-epoch maximum; no model is claimed to have converged.

## Matched latent-16 comparison

| Model | Recon BCE (nats/image) | MSE/pixel | MAE/pixel |
|---|---|---|---|
| Conv AE, latent 16 | 212.65 ± 0.10 | 0.00958 ± 0.00005 | 0.04737 ± 0.00020 |
| Conv VAE, latent 16, β = 1 (z = μ) | 216.92 ± 0.15 | 0.01130 ± 0.00005 | 0.05350 ± 0.00034 |

VAE objective terms (sampled z, fixed evaluation noise seed 1234; not comparable with the AE's BCE):

| Sampled-z BCE | KL | BCE + KL | Active dims |
|---|---|---|---|
| 222.45 ± 0.37 | 17.18 ± 0.24 | 239.64 ± 0.13 | 16/16/16 |

## Higher-reconstruction AE (separate result)

| Model | Recon BCE (nats/image) | MSE/pixel | MAE/pixel |
|---|---|---|---|
| Conv AE, latent 64 | 202.20 ± 0.08 | 0.00503 ± 0.00003 | 0.03287 ± 0.00013 |

Per-seed values: test_results_per_seed.csv.
