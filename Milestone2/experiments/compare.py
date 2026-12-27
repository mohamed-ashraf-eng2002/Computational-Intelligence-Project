"""Compare the extended AE and the VAE (both latent 16, seed 42, max 80 epochs, patience 10) on validation data.

Each model uses its own best checkpoint, chosen by its own validation objective (AE: BCE; VAE: BCE + KL).
The models are compared on the two reconstruction measures they share, evaluated deterministically:
    - reconstruction BCE (nats per image): AE output; VAE decoded from z = mu
    - per-pixel MSE: same reconstructions
The VAE's total (BCE + KL) is reported for the VAE only; it is not compared with the AE's BCE.
Writes Milestone2/results/comparison_ae_vae/{comparison.json, comparison.csv, reconstructions_ae_vae.png}.
The test set is not used.

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/compare.py
"""
import csv
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from common import CLASSES, M2_DIR, check_split, get_device, load_data  # noqa: E402

AE_RUN = M2_DIR / "results" / "ae_latent16_seed42_es80"
VAE_RUN = M2_DIR / "results" / "vae_latent16_seed42_es80"
OUT = M2_DIR / "results" / "comparison_ae_vae"
INDEX_FILE = M2_DIR / "results" / "ae_latent16_seed42" / "reconstruction_indices.json"   # same images as the baseline figure


def main():
    """Load the latent-16 AE and VAE (seed 42), compare their validation reconstructions and save the table and figure."""
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    check_split(data)
    xva, yva = data["val"]

    ck_ae = torch.load(AE_RUN / "best.pt", weights_only=False)
    ck_vae = torch.load(VAE_RUN / "best.pt", weights_only=False)
    m_ae = ae.ConvAutoencoder(16).to(device); m_ae.load_state_dict(ck_ae["model"]); m_ae.eval()
    m_vae = vaem.ConvVAE(16).to(device); m_vae.load_state_dict(ck_vae["model"]); m_vae.eval()

    ae_bce, ae_mse = ae.evaluate(m_ae, xva)
    v = vaem.evaluate(m_vae, xva)
    result = {
        "AE": {"best_epoch": ck_ae["epoch"], "selected_by": "validation BCE",
               "val_reconstruction_bce": round(ae_bce, 4), "val_mse_per_pixel": round(ae_mse, 6)},
        "VAE": {"best_epoch": ck_vae["epoch"], "selected_by": "validation total (BCE + KL)",
                "val_reconstruction_bce_mean_z": round(v["bce_mean_z"], 4), "val_mse_per_pixel_mean_z": round(v["mse_mean_z"], 6),
                "val_reconstruction_bce_sampled_z": round(v["bce"], 4), "val_kl": round(v["kl"], 4),
                "val_total": round(v["total"], 4), "val_active_dims": v["active_dims"]},
        "note": "Compare AE and VAE only on reconstruction BCE and MSE (VAE decoded from z = mu). "
                "The VAE total includes KL and is not comparable with the AE's BCE.",
        "test_set_used": False,
    }
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2))
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "best_epoch", "selected_by", "val_reconstruction_bce", "val_mse_per_pixel", "val_kl", "val_total"])
        w.writerow(["AE", ck_ae["epoch"], "val BCE", f"{ae_bce:.4f}", f"{ae_mse:.6f}", "", ""])
        w.writerow(["VAE (z = mu)", ck_vae["epoch"], "val BCE + KL", f"{v['bce_mean_z']:.4f}", f"{v['mse_mean_z']:.6f}",
                    f"{v['kl']:.4f}", f"{v['total']:.4f}"])

    # original -> AE -> VAE for the same fixed validation images
    idx = json.loads(INDEX_FILE.read_text())["val_positions"]
    x = xva[idx]
    with torch.no_grad():
        r_ae = m_ae(x)
        r_vae = m_vae.decode(m_vae.encode(x)[0])            # z = mu
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Original", "AE", "VAE"]
    fig, axes = plt.subplots(6, 10, figsize=(12, 8.2))
    for k in range(20):
        col, pair = k // 2, k % 2
        for j, img in enumerate((x[k], r_ae[k], r_vae[k])):
            a = axes[3 * pair + j, col]
            a.imshow(img.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if 3 * pair + j == 0:
                a.set_title(CLASSES[col], fontsize=9)
    for r in range(6):
        axes[r, 0].set_ylabel(names[r % 3], fontsize=9)
    fig.suptitle(f"Validation images → AE reconstruction (best epoch {ck_ae['epoch']}) → VAE reconstruction from z = μ "
                 f"(best epoch {ck_vae['epoch']}), latent 16", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "reconstructions_ae_vae.png", dpi=200)
    plt.close(fig)
    (OUT / "reconstruction_indices.json").write_text(json.dumps({"val_positions": idx, "source": str(INDEX_FILE.name)}))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
