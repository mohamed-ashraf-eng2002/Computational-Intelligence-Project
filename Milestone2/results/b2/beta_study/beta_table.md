| KL weight | Best epoch | Epochs trained | Recon BCE, z = μ | Recon BCE, sampled z | MSE/pixel (z = μ) | KL (unweighted) | β × KL | Own objective BCE + β·KL | Active dims | Sample spread ratio (collapse check) | Near-dup pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| β = 0.5 (KL-weight experiment) | 79.7 ± 0.6 | 80.0 ± 0.0 (cap 3/3) | 212.42 ± 0.08 | 216.10 ± 0.18 | 0.00999 ± 0.00004 | 24.28 ± 0.31 | 12.14 ± 0.15 | 228.24 ± 0.03 *(not comparable across β)* | 16.0 ± 0.0 | 0.846 ± 0.021 | 0/0/0 |
| β = 1 (standard VAE) | 77.7 ± 1.5 | 80.0 ± 0.0 (cap 3/3) | 215.30 ± 0.15 | 220.87 ± 0.35 | 0.01119 ± 0.00005 | 17.19 ± 0.24 | 17.19 ± 0.24 | 238.06 ± 0.11 *(not comparable across β)* | 16.0 ± 0.0 | 0.850 ± 0.019 | 0/0/0 |
| β = 2 (KL-weight experiment) | 77.7 ± 2.3 | 80.0 ± 0.0 (cap 3/3) | 221.67 ± 0.13 | 229.46 ± 0.22 | 0.01393 ± 0.00005 | 10.91 ± 0.25 | 21.83 ± 0.50 | 251.29 ± 0.32 *(not comparable across β)* | 14.7 ± 0.6 | 0.856 ± 0.012 | 0/0/0 |

Mean ± sample std over seeds 42, 123, 2026 (validation set, each run's best checkpoint by its own BCE + β·KL). The own-objective column uses a different β in each row and is not a shared metric. Spread ratio = mean pairwise pixel distance of 64 fixed prior samples / that of 64 random validation images; a collapse check only, not a measure of sample quality.

Seed-by-seed orderings (paired by seed):

- val_bce_mean_z: 0.5 < 1 in all seeds: True; 1 < 2 in all seeds: True; 1 < 0.5 in all seeds: False; 2 < 1 in all seeds: False
- val_bce_sampled_z: 0.5 < 1 in all seeds: True; 1 < 2 in all seeds: True; 1 < 0.5 in all seeds: False; 2 < 1 in all seeds: False
- val_mse_mean_z: 0.5 < 1 in all seeds: True; 1 < 2 in all seeds: True; 1 < 0.5 in all seeds: False; 2 < 1 in all seeds: False
- val_kl: 0.5 < 1 in all seeds: False; 1 < 2 in all seeds: False; 1 < 0.5 in all seeds: True; 2 < 1 in all seeds: True
- active_dims: 0.5 < 1 in all seeds: False; 1 < 2 in all seeds: False; 1 < 0.5 in all seeds: False; 2 < 1 in all seeds: True
- sample_spread_ratio: 0.5 < 1 in all seeds: True; 1 < 2 in all seeds: False; 1 < 0.5 in all seeds: False; 2 < 1 in all seeds: False
