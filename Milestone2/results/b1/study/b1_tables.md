### Architecture comparison (all trained with BCE)

| Model | Parameters | Best epoch | Epochs trained | Time/epoch (s) | Val BCE (nats/image) | Val MSE/pixel | Val MAE/pixel |
|---|---|---|---|---|---|---|---|
| conv (BCE) | 141,073 | 79.3 ± 1.2 | 80.0 ± 0.0 (cap reached 3/3) | 0.563 ± 0.069 | 211.05 ± 0.10 | 0.00948 ± 0.00005 | 0.04693 ± 0.00020 |
| fully connected (BCE) | 472,608 | 78.3 ± 2.1 | 80.0 ± 0.0 (cap reached 3/3) | 0.458 ± 0.036 | 213.07 ± 0.28 | 0.01017 ± 0.00011 | 0.05018 ± 0.00042 |
| deeper conv (BCE) | 233,425 | 78.3 ± 1.5 | 80.0 ± 0.0 (cap reached 3/3) | 0.993 ± 0.017 | 208.53 ± 0.09 | 0.00854 ± 0.00004 | 0.04360 ± 0.00024 |

### Reconstruction-loss comparison (conv architecture)

| Model | Parameters | Best epoch | Epochs trained | Time/epoch (s) | Val BCE (nats/image) | Val MSE/pixel | Val MAE/pixel |
|---|---|---|---|---|---|---|---|
| conv (BCE) | 141,073 | 79.3 ± 1.2 | 80.0 ± 0.0 (cap reached 3/3) | 0.563 ± 0.069 | 211.05 ± 0.10 | 0.00948 ± 0.00005 | 0.04693 ± 0.00020 |
| conv (MSE) | 141,073 | 79.3 ± 1.2 | 80.0 ± 0.0 (cap reached 3/3) | 0.505 ± 0.026 | 213.52 ± 0.20 | 0.00935 ± 0.00005 | 0.04664 ± 0.00021 |
| conv (L1) | 141,073 | 80.0 ± 0.0 | 80.0 ± 0.0 (cap reached 3/3) | 0.510 ± 0.006 | 225.38 ± 0.96 | 0.01010 ± 0.00005 | 0.04445 ± 0.00024 |

Mean ± sample standard deviation over seeds 42, 123 and 2026. All metrics are computed on the full validation set from each run's best checkpoint (chosen by its own validation training loss).
