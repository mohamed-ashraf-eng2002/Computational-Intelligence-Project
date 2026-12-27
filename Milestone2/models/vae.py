"""Convolutional variational autoencoder for Fashion-MNIST (CSE473 Milestone 2, Part B.2).

Same encoder/decoder widths as the autoencoder (autoencoder.py), latent size 16:
    Encoder: 1x28x28 -> Conv(32, 3x3, s2) -> 32x14x14 -> Conv(64, 3x3, s2) -> 64x7x7 -> flatten (3136)
             -> two separate heads: Linear 3136 -> 16 = mean mu,  Linear 3136 -> 16 = log-variance log(sigma^2)
    Reparameterization: z = mu + sigma * eps,  eps ~ N(0, I)       (sigma = exp(0.5 * logvar))
    Decoder: identical to the AE decoder: Linear 16 -> 3136 -> 64x7x7 -> ConvT(32) -> ConvT(1) -> sigmoid
    Generation: z ~ N(0, I) (standard normal prior) -> decoder.

Loss per batch (all terms in nats per image):
    BCE = binary cross-entropy of the reconstruction from the SAMPLED z, summed over the 784 pixels,
          averaged over the images  (the same reconstruction term as the AE)
    KL  = KL( N(mu, sigma^2) || N(0, I) ) = -0.5 * sum_j (1 + logvar_j - mu_j^2 - exp(logvar_j)),
          summed over the 16 latent dimensions, averaged over the images
    total = BCE + beta * KL. beta = 1 (default) is the standard VAE (the negative ELBO); other values (--beta) are
    KL-weight experiments. The validation total (with the run's own beta) selects the best checkpoint.

Evaluation (end of every epoch, full training and validation sets):
    - the objective terms (BCE, KL, total) use z sampled with a FIXED noise generator, so the validation
      objective is deterministic and comparable between epochs;
    - "mean-z" reconstruction metrics decode z = mu (no sampling): BCE and per-pixel MSE. These are the
      numbers to compare with the AE's reconstruction BCE and MSE (not the total, which includes KL).
    - active latent dimensions: dimensions whose average validation KL exceeds 0.01 nats (collapse check).

Fixed latent draws: 64 vectors z ~ N(0, I) from a generator seeded with 2026 (saved as fixed_latents.pt) are
decoded before training (epoch 0), at epochs 1, 2, 5, 10, 20, 40, 60 and 80 (when reached) and with the best
checkpoint, so the sample grids show how generation changes during training.

Usage (from the repository root):
    .venv/bin/python Milestone2/models/vae.py --epochs 80 --patience 10
"""
import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# allow imports from the other Milestone 2 folders
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from common import M2_DIR, REPO, check_split, get_device, load_data, set_determinism  # noqa: E402

SNAPSHOT_EPOCHS = (0, 1, 2, 5, 10, 20, 40, 60, 80)   # epochs where we save a picture of generated samples
EVAL_NOISE_SEED = 1234      # fixed reparameterization noise for evaluation
SAMPLE_SEED = 2026          # fixed prior draws for the sample grids


class ConvVAE(nn.Module):
    """Convolutional VAE: the encoder outputs a mean and a log-variance for each latent dimension."""
    def __init__(self, latent_dim=16):
        """Build the shared conv features, the mu and log-variance heads and the decoder (same as the AE)."""
        super().__init__()
        self.latent_dim = latent_dim
        # same conv layers as the AE encoder
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),           # 32 x 14 x 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),          # 64 x 7 x 7
            nn.Flatten(),                                                  # 3136
        )
        # two heads instead of one: mu and log(sigma^2)
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)                     # mean head
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)                 # log-variance head
        self.decoder = nn.Sequential(                                      # same as the AE decoder
            nn.Linear(latent_dim, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),   # 32 x 14 x 14
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),               # 1 x 28 x 28
            nn.Sigmoid(),
        )

    def encode(self, x):
        """Image batch -> (mu, logvar) of the approximate posterior q(z|x)."""
        h = self.features(x)                     # 3136 numbers per image
        return self.fc_mu(h), self.fc_logvar(h)  # 16 centres and 16 log-widths per image

    @staticmethod   # does not use any layer of the model, so it does not need "self"
    def reparameterize(mu, logvar, generator=None):
        """Reparameterization trick: z = mu + sigma * eps with eps ~ N(0, I), so gradients reach mu and sigma."""
        # eps ~ N(0, 1)
        eps = torch.randn(mu.shape, device=mu.device, generator=generator)
        # z = mu + sigma * eps, sigma = exp(0.5 * logvar)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z):
        """Latent codes z -> images in [0, 1]."""
        return self.decoder(z)

    def forward(self, x, generator=None):
        """Encode, sample z with the reparameterization trick, decode; returns (x_hat, mu, logvar)."""
        mu, logvar = self.encode(x)                       # 1. image -> mu, logvar
        z = self.reparameterize(mu, logvar, generator)    # 2. pick a random z near mu
        # 3. decode (mu, logvar also returned for the KL)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def sample(self, z):
        """Decode given prior draws z ~ N(0, I)."""
        # generation: z ~ N(0, 1) -> new images
        return self.decode(z)


def kl_per_image(mu, logvar):
    """KL(N(mu, sigma^2) || N(0, I)) summed over latent dims -> one value per image (nats)."""
    # -0.5 * sum(1 + log sigma^2 - mu^2 - sigma^2), summed over latent dims (dim=1)
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    """Returns (total = bce + beta * kl, bce, kl), each in nats per image (sum over pixels / latent dims, mean over images)."""
    bce = F.binary_cross_entropy(x_hat, x, reduction="sum") / x.shape[0]   # same reconstruction loss as the AE
    kl = kl_per_image(mu, logvar).mean()                                   # average KL per image
    # train on total; bce and kl only logged
    return bce + beta * kl, bce, kl


@torch.no_grad()
def evaluate(model, x, bs=2000, beta=1.0):
    """Objective terms with fixed sampling noise, plus mean-z reconstruction metrics. All per image / per pixel."""
    model.eval()
    # fixed noise (seed 1234) -> same eps every epoch
    g = torch.Generator(device=x.device).manual_seed(EVAL_NOISE_SEED)
    bce = kl = bce_mu = mse_mu = 0.0
    kl_dim = torch.zeros(model.latent_dim, device=x.device)   # KL of each of the 16 dimensions separately
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        mu, logvar = model.encode(xb)
        # sampled z -> objective
        x_hat = model.decode(model.reparameterize(mu, logvar, g))
        # z = mu -> compared with the AE
        x_mu = model.decode(mu)
        bce += F.binary_cross_entropy(x_hat, xb, reduction="sum").item()
        kl_terms = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())   # KL for every image AND every dimension
        kl += kl_terms.sum().item()
        kl_dim += kl_terms.sum(0)                                   # add up per dimension
        bce_mu += F.binary_cross_entropy(x_mu, xb, reduction="sum").item()
        mse_mu += F.mse_loss(x_mu, xb, reduction="sum").item()
    n = len(x)
    kl_dim = (kl_dim / n).cpu()   # average KL of each dimension
    return {"total": (bce + beta * kl) / n,         # the objective (used for early stopping)
            "bce": bce / n, "kl": kl / n,
            "bce_mean_z": bce_mu / n,               # reconstruction with z = mu  -> compare with the AE
            "mse_mean_z": mse_mu / (n * 784),
            "active_dims": int((kl_dim > 0.01).sum()),   # how many dimensions are really used (KL > 0.01)
            "kl_per_dim": kl_dim.tolist()}


def sync(device):
    """Wait for the GPU to finish, so the epoch times are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def save_grid(images, path, title, nrow=8):
    """Save a grid of images (nrow images per row) as a PNG with a title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(images)
    ncol = math.ceil(n / nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 0.9, nrow * 0.9 + 0.5))
    for k, a in enumerate(axes.flat):
        a.axis("off")
        if k < n:
            a.imshow(images[k].squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args):
    """Train one VAE with Adam on BCE + beta * KL and early stopping on the validation objective.

    Saves best.pt, history.csv, summary.json, fixed-z samples and figures.
    """
    # output folder and data
    device = get_device()
    out = Path(args.out)
    out = out if out.is_absolute() else REPO / out
    (out / "samples").mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    split_facts = check_split(data)
    xtr, xva = data["train"][0], data["val"][0]   # images only, no labels

    # 64 fixed z (seed 2026), decoded at several epochs
    z_fixed = torch.randn(64, args.latent, generator=torch.Generator().manual_seed(SAMPLE_SEED))
    torch.save(z_fixed, out / "fixed_latents.pt")
    z_fixed = z_fixed.to(device)

    # model and optimizer
    set_determinism(args.seed)
    model = ConvVAE(args.latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    order = torch.Generator().manual_seed(args.seed)          # fixed batch order for this seed
    n_params = sum(p.numel() for p in model.parameters())    # 191,265 for latent 16

    def row(epoch, run, tr, va, dt, is_best):
        """One history.csv row: running and end-of-epoch train/validation terms for this epoch."""
        return dict(epoch=epoch,
                    train_total_running=round(run[0], 4) if run else "", train_bce_running=round(run[1], 4) if run else "",
                    train_kl_running=round(run[2], 4) if run else "",
                    train_total=round(tr["total"], 4), train_bce=round(tr["bce"], 4), train_kl=round(tr["kl"], 4),
                    train_bce_mean_z=round(tr["bce_mean_z"], 4), train_mse_mean_z=round(tr["mse_mean_z"], 6),
                    val_total=round(va["total"], 4), val_bce=round(va["bce"], 4), val_kl=round(va["kl"], 4),
                    val_bce_mean_z=round(va["bce_mean_z"], 4), val_mse_mean_z=round(va["mse_mean_z"], 6),
                    val_active_dims=va["active_dims"], epoch_time_s=round(dt, 3) if dt is not None else "",
                    is_best=int(is_best))

    def snapshot(epoch, tag=None):
        """Decode the 64 fixed prior draws and save them (as .pt and .png)."""
        model.eval()
        imgs = model.sample(z_fixed)
        torch.save(imgs.cpu(), out / "samples" / f"{tag or f'epoch_{epoch:03d}'}.pt")
        save_grid(imgs, out / "samples" / f"{tag or f'epoch_{epoch:03d}'}.png",
                  f"VAE samples from 64 fixed z ~ N(0, I), {'best checkpoint' if tag else f'epoch {epoch}'}")

    # epoch 0 = untrained model
    tr, va = evaluate(model, xtr, beta=args.beta), evaluate(model, xva, beta=args.beta)
    history = [row(0, None, tr, va, None, False)]
    kl_dims = {0: va["kl_per_dim"]}
    snapshot(0)   # what the untrained model "generates" (just grey noise)
    print(f"epoch  0: val total {va['total']:.2f} = BCE {va['bce']:.2f} + KL {va['kl']:.2f}")
    best, since_best, stopped_early = math.inf, 0, False
    # One epoch = one pass over the 48,000 training images in a new random order (seeded)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=order).to(device)
        run = torch.zeros(3, device=device)   # running totals of [total, bce, kl]
        sync(device); t0 = time.perf_counter()
        for i in range(0, len(xtr), args.batch_size):
            xb = xtr[perm[i:i + args.batch_size]]                        # 128 images
            x_hat, mu, logvar = model(xb)                                # forward: rebuilt images + mu + logvar
            total, bce, kl = vae_loss(x_hat, xb, mu, logvar, args.beta)  # loss = BCE + beta * KL
            opt.zero_grad()                                              # clear old gradients
            total.backward()                                             # gradients of the TOTAL loss
            opt.step()                                                   # Adam updates the weights
            run += torch.stack([total.detach(), bce.detach(), kl.detach()]) * len(xb)
        sync(device); dt = time.perf_counter() - t0
        run = (run / len(xtr)).tolist()   # averages over the epoch
        tr, va = evaluate(model, xtr, beta=args.beta), evaluate(model, xva, beta=args.beta)
        vals = run + [tr["total"], va["total"], va["bce"], va["kl"], va["mse_mean_z"]]
        if not all(math.isfinite(v) for v in vals):   # stop if anything became NaN / infinite
            raise RuntimeError(f"non-finite loss at epoch {epoch}")
        # Early stopping on the validation objective (BCE + beta * KL), evaluated
        # with fixed sampling noise so epochs are comparable
        is_best = va["total"] < best
        since_best = 0 if is_best else since_best + 1
        if is_best:
            best = va["total"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": {k: v for k, v in va.items()},
                        "config": vars(args)}, out / "best.pt")
        history.append(row(epoch, run, tr, va, dt, is_best))
        kl_dims[epoch] = va["kl_per_dim"]
        with open(out / "history.csv", "w", newline="") as f:   # rewrite the history every epoch
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        if epoch in SNAPSHOT_EPOCHS:   # at epochs 1, 2, 5, 10 ... save a picture of generated images
            snapshot(epoch)
        print(f"epoch {epoch:2d}: val total {va['total']:.2f} = BCE {va['bce']:.2f} + KL {va['kl']:.2f} | "
              f"mean-z BCE {va['bce_mean_z']:.2f} MSE {va['mse_mean_z']:.5f} | active dims {va['active_dims']} | "
              f"{dt:.2f}s{'  <- best' if is_best else ''}")
        if args.patience is not None and since_best >= args.patience:   # 10 epochs without improvement -> stop
            stopped_early = True
            print(f"early stopping: no validation improvement for {args.patience} epochs")
            break

    # reload the best checkpoint and save the outputs
    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"])
    snapshot(ck["epoch"], tag="best")                    # generated images of the best model
    (out / "kl_per_dim.json").write_text(json.dumps({str(k): v for k, v in kl_dims.items()}))
    b = min(history[1:], key=lambda h: h["val_total"])   # the best epoch's row
    summary = {
        "model": "ConvVAE", "latent_dim": args.latent, "parameters": n_params, "seed": args.seed,
        "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
        "epochs_run": len(history) - 1, "stopped_early": stopped_early, "optimizer": "Adam", "lr": args.lr,
        "beta": args.beta,
        "loss": f"total = BCE + beta * KL with beta = {args.beta}; BCE summed over 784 pixels and KL summed over latent "
                "dims, both mean over images (nats/image)",
        "selection": "lowest validation total (BCE + beta * KL with this run's beta, fixed evaluation noise)",
        "initial_val_total": history[0]["val_total"], "best_epoch": b["epoch"],
        "best_val": {k: b[k] for k in ("val_total", "val_bce", "val_kl", "val_bce_mean_z", "val_mse_mean_z",
                                       "val_active_dims")},
        "final_val_total": history[-1]["val_total"],
        "mean_epoch_time_s": round(sum(h["epoch_time_s"] for h in history[1:]) / (len(history) - 1), 3),
        "eval_noise_seed": EVAL_NOISE_SEED, "sample_seed": SAMPLE_SEED,
        "split": split_facts, "test_set_used": False,   # written down: test set NOT used
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    make_figures(out, history, args.beta)
    print(f"best epoch {b['epoch']}: val total {b['val_total']} (BCE {b['val_bce']} + KL {b['val_kl']}), "
          f"mean-z BCE {b['val_bce_mean_z']}, MSE {b['val_mse_mean_z']} -> {out}")


def make_figures(out, history, beta=1.0):
    """Save the training curves (objective, BCE, KL) and how the fixed-z samples change over the epochs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history[1:]]
    best = min(history[1:], key=lambda h: h["val_total"])["epoch"]
    tot = "BCE + KL" if beta == 1 else f"BCE + {beta:g} x KL"
    # three curves: total, BCE, KL
    for key, label, fname in [("total", f"Total loss: {tot} (nats per image)", "loss_total.png"),
                              ("bce", "Reconstruction BCE, sampled z (nats per image)", "loss_bce.png"),
                              ("kl", "KL divergence (nats per image)", "loss_kl.png")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(ep, [h[f"train_{key}"] for h in history[1:]], "o-", ms=3, label="Training")
        ax.plot(ep, [h[f"val_{key}"] for h in history[1:]], "o-", ms=3, label="Validation")
        ax.axvline(best, color="gray", ls="--", lw=1, label=f"best epoch ({best}, by validation total)")
        ax.set_xlabel("Epoch"); ax.set_ylabel(label)
        ax.set_title(f"VAE (latent {len(json.loads((out / 'kl_per_dim.json').read_text())['0'])}, beta {beta:g}): "
                     f"{label.split(' (')[0]}")
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(out / fname, dpi=200); plt.close(fig)

    # sample evolution: the same 12 fixed draws at each saved epoch and at the best checkpoint
    snaps = sorted(p for p in (out / "samples").glob("epoch_*.pt"))
    rows = [(f"epoch {int(p.stem.split('_')[1])}", torch.load(p)) for p in snaps]
    rows.append((f"best (ep {best})", torch.load(out / "samples" / "best.pt")))
    fig, axes = plt.subplots(len(rows), 12, figsize=(12 * 0.85, len(rows) * 0.9 + 0.6))
    for r, (name, imgs) in enumerate(rows):
        for c in range(12):
            a = axes[r, c]
            a.imshow(imgs[c].squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("VAE samples from the same 12 fixed draws z ~ N(0, I) during training", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "samples_evolution.png", dpi=200)
    plt.close(fig)


def main():
    """Parse the command line and train one run (see the usage at the top of the file)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latent", type=int, default=16)                       # size of z
    ap.add_argument("--epochs", type=int, default=80, help="maximum number of epochs")
    ap.add_argument("--patience", type=int, default=10)                     # early stopping patience
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beta", type=float, default=1.0, help="KL weight (1 = standard VAE)")   # 0.5 / 1 / 2 in the beta study
    ap.add_argument("--out", default=None, help="output folder (default Milestone2/results/vae_latent<L>_seed<S>_es<E>; "
                    "beta != 1: Milestone2/results/b2/vae_latent<L>_beta<B>_seed<S>_es<E>)")
    args = ap.parse_args()
    if args.out is None:
        name = (f"vae_latent{args.latent}_seed{args.seed}_es{args.epochs}" if args.beta == 1 else
                f"b2/vae_latent{args.latent}_beta{args.beta:g}_seed{args.seed}_es{args.epochs}")
        args.out = str((M2_DIR / "results" / name).relative_to(REPO))
    train(args)


if __name__ == "__main__":
    main()
