"""Latent-dimensionality study: AE and VAE at latent sizes 2, 16 and 64 (seed 42, batch 128, Adam 1e-3,
at most 80 epochs, patience 10, Milestone 1 split). Run after the six models have been trained.

For each latent size it reloads each model's best checkpoint (chosen by the model's own validation objective)
and evaluates the validation set:
    AE : reconstruction BCE (nats/image, sum over 784 pixels, mean over images) and per-pixel MSE
    VAE: the same two reconstruction measures, decoded from z = mu (comparable with the AE), plus the
         objective terms with fixed evaluation noise: BCE from sampled z, KL, total = BCE + KL
The AE's BCE is never ranked against the VAE's total.

Outputs in Milestone2/results/latent_study/:
    latent_table.csv / .md / .json            the table
    recon_latent{2,16,64}.png                 original / AE / VAE (z = mu) for the 20 fixed validation images
    vae_samples_latent{2,16,64}.png           64 prior draws z ~ N(0, I) from a generator seeded 2026
    latent2d_ae.png, latent2d_vae_mu.png      2-D validation latents coloured by class (labels used only for colour)
The test set is not used.

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/latent_study.py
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

R = M2_DIR / "results"
OUT = R / "latent_study"
DIMS = (2, 16, 64)
INDEX_FILE = R / "ae_latent16_seed42" / "reconstruction_indices.json"


def run_dirs(L):
    """Result folders of the seed-42 AE and VAE with latent size L."""
    return R / f"ae_latent{L}_seed42_es80", R / f"vae_latent{L}_seed42_es80"


def load_models(L, device):
    """Load the best checkpoints of the AE and VAE with latent size L (evaluation mode)."""
    ad, vd = run_dirs(L)
    ck_a = torch.load(ad / "best.pt", weights_only=False)
    ck_v = torch.load(vd / "best.pt", weights_only=False)
    m_a = ae.ConvAutoencoder(L).to(device); m_a.load_state_dict(ck_a["model"]); m_a.eval()
    m_v = vaem.ConvVAE(L).to(device); m_v.load_state_dict(ck_v["model"]); m_v.eval()
    return m_a, m_v, ck_a, ck_v


def main():
    """Latent-size study (L = 2, 16, 64, seed 42): validation table, reconstructions, prior samples and 2-D latent plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    check_split(data)
    xva, yva = data["val"]
    idx = json.loads(INDEX_FILE.read_text())["val_positions"]

    rows = []
    for L in DIMS:
        m_a, m_v, ck_a, ck_v = load_models(L, device)
        ad, vd = run_dirs(L)
        sa, sv = json.loads((ad / "summary.json").read_text()), json.loads((vd / "summary.json").read_text())
        a_bce, a_mse = ae.evaluate(m_a, xva)
        v = vaem.evaluate(m_v, xva)
        for model, s, ck in (("AE", sa, ck_a), ("VAE", sv, ck_v)):
            reached_cap = s["epochs_run"] == 80 and not s["stopped_early"]
            base = dict(latent_dim=L, model=model, best_epoch=ck["epoch"], epochs_run=s["epochs_run"],
                        stopped_early=s["stopped_early"], reached_epoch_cap=reached_cap, parameters=s["parameters"])
            if model == "AE":
                rows.append(dict(base, val_recon_bce=round(a_bce, 4), val_mse_per_pixel=round(a_mse, 6),
                                 val_bce_sampled_z="", val_kl="", val_total="", val_active_dims=""))
            else:
                rows.append(dict(base, val_recon_bce=round(v["bce_mean_z"], 4), val_mse_per_pixel=round(v["mse_mean_z"], 6),
                                 val_bce_sampled_z=round(v["bce"], 4), val_kl=round(v["kl"], 4),
                                 val_total=round(v["total"], 4), val_active_dims=v["active_dims"]))

        # original / AE / VAE reconstructions for the fixed images
        x = xva[idx]
        with torch.no_grad():
            r_a, r_v = m_a(x), m_v.decode(m_v.encode(x)[0])
        fig, axes = plt.subplots(6, 10, figsize=(12, 8.2))
        for k in range(20):
            col, pair = k // 2, k % 2
            for j, img in enumerate((x[k], r_a[k], r_v[k])):
                a = axes[3 * pair + j, col]
                a.imshow(img.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([])
                if 3 * pair + j == 0:
                    a.set_title(CLASSES[col], fontsize=9)
        for r_ in range(6):
            axes[r_, 0].set_ylabel(["Original", "AE", "VAE"][r_ % 3], fontsize=9)
        fig.suptitle(f"Latent size {L}: validation images → AE reconstruction (best epoch {ck_a['epoch']}) → "
                     f"VAE reconstruction from z = μ (best epoch {ck_v['epoch']})", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / f"recon_latent{L}.png", dpi=200); plt.close(fig)

        # VAE prior samples, fixed draws
        z = torch.randn(64, L, generator=torch.Generator().manual_seed(vaem.SAMPLE_SEED)).to(device)
        imgs = m_v.sample(z)
        torch.save(imgs.cpu(), OUT / f"vae_samples_latent{L}.pt")
        vaem.save_grid(imgs, OUT / f"vae_samples_latent{L}.png",
                       f"VAE latent {L}: 64 samples from fixed draws z ~ N(0, I) (seed {vaem.SAMPLE_SEED}), "
                       f"best checkpoint (epoch {ck_v['epoch']})")

        # 2-D latent scatter plots (labels only colour the points)
        if L == 2:
            with torch.no_grad():
                z_ae = torch.cat([m_a.encode(xva[i:i + 2000]) for i in range(0, len(xva), 2000)]).cpu()
                z_mu = torch.cat([m_v.encode(xva[i:i + 2000])[0] for i in range(0, len(xva), 2000)]).cpu()
            torch.save({"ae": z_ae, "vae_mu": z_mu, "labels": yva.cpu()}, OUT / "latent2d_points.pt")
            for zz, name, title in ((z_ae, "latent2d_ae.png", "AE encoder outputs z"),
                                    (z_mu, "latent2d_vae_mu.png", "VAE posterior means μ")):
                fig, ax = plt.subplots(figsize=(8, 7))
                cmap = plt.get_cmap("tab10")
                for c in range(10):
                    sel = yva.cpu() == c
                    ax.scatter(zz[sel, 0], zz[sel, 1], s=2, alpha=0.5, color=cmap(c), label=CLASSES[c])
                if "VAE" in title:
                    import numpy as np
                    t = np.linspace(0, 2 * np.pi, 200)
                    for rr in (1, 2):
                        ax.plot(rr * np.cos(t), rr * np.sin(t), "k--", lw=0.8)
                    ax.text(0, 2.05, "prior N(0, I): 1σ and 2σ circles", ha="center", fontsize=8)
                ax.set_xlabel("latent dimension 1"); ax.set_ylabel("latent dimension 2")
                ax.set_title(f"Latent size 2: {title} for the 12,000 validation images\n"
                             "(colour = class, used only for this plot)", fontsize=10)
                ax.legend(markerscale=5, fontsize=8, loc="best")
                ax.grid(alpha=0.3)
                fig.tight_layout(); fig.savefig(OUT / name, dpi=200); plt.close(fig)

    with open(OUT / "latent_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (OUT / "latent_table.json").write_text(json.dumps(rows, indent=2))
    md = ["| Latent | Model | Best epoch | Epochs run (cap reached) | Val recon BCE | Val MSE/pixel | VAE: BCE sampled z | VAE: KL | VAE: total | Active dims |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r_ in rows:
        md.append(f"| {r_['latent_dim']} | {r_['model']} | {r_['best_epoch']} | {r_['epochs_run']} ({'yes' if r_['reached_epoch_cap'] else 'no'}) | "
                  f"{r_['val_recon_bce']} | {r_['val_mse_per_pixel']} | {r_['val_bce_sampled_z'] or '–'} | {r_['val_kl'] or '–'} | "
                  f"{r_['val_total'] or '–'} | {r_['val_active_dims'] if r_['val_active_dims'] != '' else '–'} |")
    md.append("\nVAE reconstruction BCE and MSE are decoded from z = μ; the VAE total includes KL and is not comparable "
              "with the AE's BCE.")
    (OUT / "latent_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
