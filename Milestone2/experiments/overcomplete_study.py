"""Undercomplete versus overcomplete latent representations (conv AE, BCE; validation set only).

Added after the final selection and the one-time test evaluation, as an extra validation-only study. It does not change
the frozen selection (results/final/) and does not read the test set.

Runs compared (seeds 42, 123, 2026; batch 128, Adam 1e-3, at most 80 epochs, patience 10; Milestone 1 split):
    L = 2, 16, 64   existing undercomplete conv AEs (same runs as the latent-size study)
    L = 1024        new overcomplete conv AE (more code values than the 784 input pixels):
                    results/overcomplete/ae_latent1024_seed<S>_es80, trained with models/autoencoder.py --latent 1024

Measures (each run evaluated from its best checkpoint, chosen by its own validation BCE):
    - reconstruction on the 12,000 validation images: BCE per image (nats), MSE per pixel, MAE per pixel;
    - identity check: 1,000 images of uniform random noise in [0, 1] (CPU generator, seed NOISE_SEED) are passed through
      the AE and the per-pixel MSE of their reconstructions is measured. A network that has learned to copy any input
      reconstructs noise well (MSE near 0); a network that has learned clothing structure does not. Reference value:
      outputting 0.5 for every pixel gives MSE 1/12 = 0.0833 on uniform noise;
    - code usage: principal components of the 12,000 validation codes; the number of components needed to explain 99 %
      of the code variance (how many directions of the L-dimensional code the encoder really uses).

Outputs in results/overcomplete/study/: overcomplete_table.csv / .md / .json, oc_val_bce.png, oc_noise_mse.png,
oc_reconstructions.png (20 fixed validation images: L = 64 and L = 1024), oc_noise_reconstructions.png.

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/overcomplete_study.py
"""
import csv
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
from common import M2_DIR, check_split, get_device, load_data  # noqa: E402

R = M2_DIR / "results"
OUT = R / "overcomplete" / "study"
SEEDS = (42, 123, 2026)
DIMS = (2, 16, 64, 1024)
NOISE_SEED = 0
N_NOISE = 1000
INDEX_FILE = R / "ae_latent16_seed42" / "reconstruction_indices.json"   # same 20 images as the other figures


def run_dir(L, seed):
    """Result folder of the conv AE run with latent size L and a seed."""
    if L == 1024:
        return R / "overcomplete" / f"ae_latent1024_seed{seed}_es80"
    if L == 16 and seed == 42:
        return R / "ae_latent16_seed42_es80"
    if L == 16:
        return R / "b1" / f"ae_conv_bce_latent16_seed{seed}_es80"     # reproduced exactly by autoencoder.py
    return R / f"ae_latent{L}_seed{seed}_es80"


def load(L, seed, device):
    """Load an AE run at its best checkpoint, with its summary."""
    d = run_dir(L, seed)
    ck = torch.load(d / "best.pt", weights_only=False)
    m = ae.ConvAutoencoder(L).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck, json.loads((d / "summary.json").read_text()), d


@torch.no_grad()
def metrics(model, x, bs=2000):
    """Validation BCE per image, MSE and MAE per pixel, and the latent codes of all images."""
    bce = sse = sae = 0.0
    codes = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        z = model.encode(xb)
        out = model.decode(z)
        codes.append(z.double().cpu())
        bce += F.binary_cross_entropy(out, xb, reduction="sum").item()
        sse += F.mse_loss(out, xb, reduction="sum").item()
        sae += F.l1_loss(out, xb, reduction="sum").item()
    n = len(x)
    return {"bce": bce / n, "mse": sse / (n * 784), "mae": sae / (n * 784)}, torch.cat(codes)


def components_99(codes):
    """Number of principal components that explain 99 % of the variance of the codes (rows = images)."""
    c = codes - codes.mean(0)
    s = torch.linalg.svdvals(c)
    var = s.pow(2)
    frac = torch.cumsum(var, 0) / var.sum()
    return int((frac < 0.99).sum().item()) + 1


def ms(v, d):
    """Format values as 'mean ± sample std' over the seeds."""
    return f"{statistics.mean(v):.{d}f} ± {statistics.stdev(v):.{d}f}"


def main():
    """Undercomplete (L = 2, 16, 64) vs overcomplete (L = 1024) AE on validation data: table, noise test, figures."""
    device = get_device()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} already exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    check_split(data)
    xva = data["val"][0]
    noise = torch.rand(N_NOISE, 1, 28, 28, generator=torch.Generator().manual_seed(NOISE_SEED)).to(device)

    rows = []
    for L in DIMS:
        for seed in SEEDS:
            model, ck, summ, d = load(L, seed, device)
            assert summ["latent_dim"] == L and summ["seed"] == seed and summ["test_set_used"] is False
            assert summ["batch_size"] == 128 and (summ.get("epochs") or summ.get("max_epochs")) == 80 and summ["patience"] == 10 and summ["lr"] == 1e-3
            val, codes = metrics(model, xva)
            nz, _ = metrics(model, noise)
            rows.append(dict(latent_dim=L, seed=seed, directory=str(d.relative_to(M2_DIR)), parameters=summ["parameters"],
                             best_epoch=ck["epoch"], epochs_run=summ["epochs_run"], mean_epoch_time_s=summ["mean_epoch_time_s"],
                             val_bce=val["bce"], val_mse=val["mse"], val_mae=val["mae"], logged_val_bce=ck["val_bce"] if "val_bce" in ck else ck["val"]["bce"],
                             noise_mse=nz["mse"], code_components_99=components_99(codes)))
            print({k: rows[-1][k] for k in ("latent_dim", "seed", "best_epoch", "val_bce", "noise_mse", "code_components_99")})

    with open(OUT / "overcomplete_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for L in DIMS:
        r = [x for x in rows if x["latent_dim"] == L]
        summary.append(dict(latent_dim=L, kind="overcomplete" if L > 784 else "undercomplete", parameters=r[0]["parameters"],
                            best_epoch=ms([x["best_epoch"] for x in r], 1), val_bce=ms([x["val_bce"] for x in r], 2),
                            val_mse=ms([x["val_mse"] for x in r], 5), val_mae=ms([x["val_mae"] for x in r], 4),
                            noise_mse=ms([x["noise_mse"] for x in r], 4),
                            code_components_99="/".join(str(x["code_components_99"]) for x in r),
                            val_bce_values=[x["val_bce"] for x in r], noise_mse_values=[x["noise_mse"] for x in r]))
    md = ["| Latent L | Type | Parameters | Best epoch | BCE / image | MSE / pixel | MAE / pixel | Noise MSE / pixel | Components for 99 % code variance (per seed) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['latent_dim']} | {s['kind']} | {s['parameters']:,} | {s['best_epoch']} | {s['val_bce']} | {s['val_mse']} | "
                  f"{s['val_mae']} | {s['noise_mse']} | {s['code_components_99']} |")
    md += ["", f"Validation set (12,000 images), mean ± sample std over seeds {', '.join(map(str, SEEDS))}. Noise MSE: {N_NOISE} "
           f"uniform-noise images (seed {NOISE_SEED}); outputting 0.5 everywhere gives 0.0833. The test set is not used."]
    (OUT / "overcomplete_table.md").write_text("\n".join(md) + "\n")
    consistent = {
        "val_bce_1024_below_64_every_seed": all(
            next(x for x in rows if x["latent_dim"] == 1024 and x["seed"] == s)["val_bce"]
            < next(x for x in rows if x["latent_dim"] == 64 and x["seed"] == s)["val_bce"] for s in SEEDS),
        "noise_mse_1024_below_64_every_seed": all(
            next(x for x in rows if x["latent_dim"] == 1024 and x["seed"] == s)["noise_mse"]
            < next(x for x in rows if x["latent_dim"] == 64 and x["seed"] == s)["noise_mse"] for s in SEEDS),
    }
    (OUT / "overcomplete_results.json").write_text(json.dumps(
        {"runs": rows, "summary": summary, "per_seed_comparisons": consistent, "noise_seed": NOISE_SEED,
         "n_noise_images": N_NOISE, "noise_reference_mse_constant_half": 1 / 12, "test_set_used": False}, indent=2))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bar(key, ylabel, path, ref=None):
        """Bar chart of one metric per latent size (mean, std error bar, seeds as dots); optional reference line."""
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for i, L in enumerate(DIMS):
            v = [x[key] for x in rows if x["latent_dim"] == L]
            ax.bar(i, statistics.mean(v), yerr=statistics.stdev(v), color="#C44E52" if L > 784 else "#4C72B0", capsize=4)
            ax.scatter([i] * len(v), v, color="black", s=10, zorder=3)
        if ref is not None:
            ax.axhline(ref, ls="--", color="grey", lw=1)
        ax.set_xticks(range(len(DIMS)), [f"L = {L}\n({'over' if L > 784 else 'under'}complete)" for L in DIMS], fontsize=8)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    bar("val_bce", "Validation BCE (nats / image)", OUT / "oc_val_bce.png")
    bar("noise_mse", "Noise reconstruction MSE / pixel", OUT / "oc_noise_mse.png", ref=1 / 12)

    idx = json.loads(INDEX_FILE.read_text())["val_positions"]
    m64 = load(64, 42, device)[0]
    m1024 = load(1024, 42, device)[0]
    with torch.no_grad():
        xs = xva[idx]
        grids = [("Original", xs), ("AE, L = 64", m64(xs)), ("AE, L = 1024", m1024(xs))]
        ns = noise[:10]
        ngrids = [("Noise input", ns), ("AE, L = 16", load(16, 42, device)[0](ns)), ("AE, L = 64", m64(ns)), ("AE, L = 1024", m1024(ns))]
    for g, path, title in ((grids, OUT / "oc_reconstructions.png", "20 fixed validation images (seed 42)"),
                           (ngrids, OUT / "oc_noise_reconstructions.png", "Uniform-noise inputs and their reconstructions (seed 42)")):
        n = len(g[0][1])
        fig, axes = plt.subplots(len(g), n, figsize=(n * 0.62, len(g) * 0.75 + 0.3))
        for r, (name, imgs) in enumerate(g):
            for c in range(n):
                a = axes[r, c]
                a.imshow(imgs[c].squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([])
            axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7)
        fig.suptitle(title, fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(open(OUT / "overcomplete_table.md").read())


if __name__ == "__main__":
    main()
