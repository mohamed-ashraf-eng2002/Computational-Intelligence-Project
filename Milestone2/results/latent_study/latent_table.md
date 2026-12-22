| Latent | Model | Best epoch | Epochs run (cap reached) | Val recon BCE | Val MSE/pixel | VAE: BCE sampled z | VAE: KL | VAE: total | Active dims |
|---|---|---|---|---|---|---|---|---|---|
| 2 | AE | 78 | 80 (yes) | 257.3834 | 0.029838 | – | – | – | – |
| 2 | VAE | 79 | 80 (yes) | 255.8219 | 0.029 | 256.7113 | 6.573 | 263.2843 | 2 |
| 16 | AE | 78 | 80 (yes) | 211.1619 | 0.009529 | – | – | – | – |
| 16 | VAE | 78 | 80 (yes) | 215.4533 | 0.011243 | 221.2233 | 16.9514 | 238.1746 | 16 |
| 64 | AE | 78 | 80 (yes) | 200.5862 | 0.004931 | – | – | – | – |
| 64 | VAE | 78 | 80 (yes) | 214.9683 | 0.011013 | 221.1568 | 17.6851 | 238.8419 | 24 |

VAE reconstruction BCE and MSE are decoded from z = μ; the VAE total includes KL and is not comparable with the AE's BCE.
