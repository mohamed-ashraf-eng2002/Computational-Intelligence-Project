| Latent L | Type | Parameters | Best epoch | BCE / image | MSE / pixel | MAE / pixel | Noise MSE / pixel | Components for 99 % code variance (per seed) |
|---|---|---|---|---|---|---|---|---|
| 2 | undercomplete | 53,251 | 74.7 ± 3.5 | 256.84 ± 0.89 | 0.02955 ± 0.00047 | 0.0979 ± 0.0003 | 0.1583 ± 0.0083 | 2/2/2 |
| 16 | undercomplete | 141,073 | 79.3 ± 1.2 | 211.05 ± 0.10 | 0.00948 ± 0.00005 | 0.0469 ± 0.0002 | 0.1035 ± 0.0005 | 15/15/15 |
| 64 | undercomplete | 442,177 | 79.0 ± 1.0 | 200.59 ± 0.07 | 0.00493 ± 0.00002 | 0.0324 ± 0.0001 | 0.0992 ± 0.0013 | 59/59/59 |
| 1024 | overcomplete | 6,464,257 | 79.0 ± 1.7 | 190.04 ± 0.11 | 0.00047 ± 0.00002 | 0.0107 ± 0.0002 | 0.0354 ± 0.0015 | 541/565/560 |

Validation set (12,000 images), mean ± sample std over seeds 42, 123, 2026. Noise MSE: 1000 uniform-noise images (seed 0); outputting 0.5 everywhere gives 0.0833. The test set is not used.
