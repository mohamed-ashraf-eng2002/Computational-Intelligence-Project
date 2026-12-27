"""Convolutional autoencoder baseline for Fashion-MNIST (CSE473 Milestone 2, Part B.1).

    Encoder: 1x28x28 -> Conv(32, 3x3, stride 2) -> 32x14x14 -> Conv(64, 3x3, stride 2) -> 64x7x7
             -> flatten (3136) -> Linear -> z (latent_dim, 16 for the baseline)
    Decoder: z -> Linear -> 3136 -> 64x7x7 -> ConvTranspose(32) -> 32x14x14
             -> ConvTranspose(1) -> 1x28x28 -> sigmoid (outputs in (0, 1), like the inputs)
    Hidden activations: ReLU. No batch normalization, no dropout.

Loss: binary cross-entropy between each output pixel and the input pixel (input values in
[0, 1] are used as soft targets), summed over the 784 pixels and averaged over the images
(units: nats per image). The same reconstruction term will be used for the VAE, so the two
models can be compared directly. Per-pixel MSE is logged as an easier-to-read second metric.
Optimizer: Adam, lr 1e-3, betas (0.9, 0.999), no weight decay, no schedule.

The best checkpoint is the epoch with the lowest validation BCE. The test set is not used.

Usage (from the repository root):
    .venv/bin/python Milestone2/models/autoencoder.py                      # baseline: latent 16, seed 42, batch 128, 30 epochs
    .venv/bin/python Milestone2/models/autoencoder.py --latent 32 --out Milestone2/results/ae_latent32_seed42
    .venv/bin/python Milestone2/models/autoencoder.py --epochs 80 --patience 10 --out Milestone2/results/ae_latent16_seed42_es80
With --patience P, training stops after P consecutive epochs without a new lowest validation BCE
(--epochs is then the maximum). Without --patience every epoch is run (the 30-epoch baseline).
"""
import argparse
import csv
import json
import math
import platform     # records the Python version in summary.json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# allow imports from the other Milestone 2 folders
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from common import CLASSES, M2_DIR, REPO, check_split, get_device, load_data, set_determinism  # noqa: E402


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder: two stride-2 convolutions -> latent code of size L -> mirrored decoder."""
    def __init__(self, latent_dim=16):
        """Build the encoder (conv 32, conv 64, linear 3136 -> L) and the mirrored decoder (ending in sigmoid)."""
        super().__init__()
        self.latent_dim = latent_dim   # L = size of the code z (2, 16, 64 or 1024 in our studies)
        # ---- ENCODER: image -> code ----
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),           # 32 x 14 x 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),          # 64 x 7 x 7
            nn.Flatten(),                                                  # 3136
            nn.Linear(64 * 7 * 7, latent_dim),                             # z
        )
        # ---- DECODER: code -> image (the encoder in reverse) ----
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7), nn.ReLU(),   # L numbers -> 3136 numbers
            nn.Unflatten(1, (64, 7, 7)),                    # 3136 -> back to the shape 64 x 7 x 7
            # transposed conv doubles the size; output_padding=1 gives 14 (not 13)
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),   # 32 x 14 x 14
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),               # 1 x 28 x 28
            nn.Sigmoid(),   # squeeze every pixel into 0..1, like the real images
        )

    def encode(self, x):
        """Image batch (N, 1, 28, 28) -> latent codes (N, L)."""
        return self.encoder(x)

    def decode(self, z):
        """Latent codes (N, L) -> reconstructed images in [0, 1]."""
        return self.decoder(z)

    def forward(self, x):
        """Encode, then decode: returns the reconstruction of x."""
        return self.decode(self.encode(x))


def recon_loss(x_hat, x):
    """BCE summed over pixels, averaged over images (nats per image)."""
    # sum over pixels / number of images = loss per image
    return F.binary_cross_entropy(x_hat, x, reduction="sum") / x.shape[0]


@torch.no_grad()   # only measuring, no training -> no gradients
def evaluate(model, x, bs=2000):
    """Mean BCE per image (summed over 784 pixels) and MSE per pixel on x, in batches, without gradients."""
    model.eval()
    bce = mse = 0.0
    for i in range(0, len(x), bs):        # 2,000 images at a time (memory)
        xb = x[i:i + bs]
        out = model(xb)                   # rebuilt images
        bce += F.binary_cross_entropy(out, xb, reduction="sum").item()   # total BCE
        mse += F.mse_loss(out, xb, reduction="sum").item()               # total squared error
    return bce / len(x), mse / (len(x) * 784)        # BCE per image, MSE per pixel


def sync(device):
    """Wait for the GPU to finish, so the epoch times are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(args):
    """Train one AE with Adam and early stopping on validation BCE; save best.pt, history.csv, summary.json, figures."""
    # output folder and data
    device = get_device()
    out = Path(args.out)                              # e.g. Milestone2/results/ae_latent16_seed42_es80
    out = out if out.is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(device)                          # same split as Milestone 1
    split_facts = check_split(data)                   # stop if the split is wrong
    xtr, _ = data["train"]                            # 48,000 training images (labels not needed: "_")
    xva, _ = data["val"]                              # 12,000 validation images

    # model and optimizer
    set_determinism(args.seed)
    model = ConvAutoencoder(args.latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)          # Adam, lr 0.001 (PyTorch's own here)
    order = torch.Generator().manual_seed(args.seed)                 # same batch order for every run with this seed
    n_params = sum(p.numel() for p in model.parameters())           # 141,073 for latent 16

    # Epoch 0: evaluate the untrained model as a reference point
    history = []   # one row of numbers per epoch -> history.csv
    tr_bce, tr_mse = evaluate(model, xtr)
    va_bce, va_mse = evaluate(model, xva)
    history.append(dict(epoch=0, train_bce_running="", train_bce=round(tr_bce, 4), train_mse=round(tr_mse, 6),
                        val_bce=round(va_bce, 4), val_mse=round(va_mse, 6), epoch_time_s="", is_best=0))
    print(f"epoch  0 (before training): train BCE {tr_bce:.2f} | val BCE {va_bce:.2f} | val MSE {va_mse:.5f}")
    best, since_best, stopped_early = math.inf, 0, False
    # One epoch = one pass over the 48,000 training images in a new random order (seeded)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=order).to(device)   # shuffled order of the images
        running = torch.zeros((), device=device)                      # running total of the loss
        sync(device); t0 = time.perf_counter()
        for i in range(0, len(xtr), args.batch_size):                 # 375 batches of 128
            xb = xtr[perm[i:i + args.batch_size]]                     # 128 images
            # target = the image itself (no labels)
            loss = recon_loss(model(xb), xb)    # forward + loss: rebuild and compare with the original
            opt.zero_grad()                     # clear old gradients
            loss.backward()                     # compute gradients
            opt.step()                          # Adam updates the weights
            running += loss.detach() * len(xb)
        sync(device); dt = time.perf_counter() - t0
        run_bce = running.item() / len(xtr)                 # average training loss during the epoch
        tr_bce, tr_mse = evaluate(model, xtr)               # measure on all training images
        va_bce, va_mse = evaluate(model, xva)               # measure on all validation images
        # stop on NaN / inf
        if not all(math.isfinite(v) for v in (run_bce, tr_bce, va_bce, va_mse)):
            raise RuntimeError(f"non-finite loss at epoch {epoch}")
        # Early stopping: keep the checkpoint with the lowest validation BCE and
        # stop after `patience` epochs without improvement
        is_best = va_bce < best                               # better than every earlier epoch?
        since_best = 0 if is_best else since_best + 1         # reset the counter, or add 1
        if is_best:
            best = va_bce
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_bce": va_bce, "val_mse": va_mse,
                        "config": vars(args)}, out / "best.pt")
        history.append(dict(epoch=epoch, train_bce_running=round(run_bce, 4), train_bce=round(tr_bce, 4),
                            train_mse=round(tr_mse, 6), val_bce=round(va_bce, 4), val_mse=round(va_mse, 6),
                            epoch_time_s=round(dt, 3), is_best=int(is_best)))
        print(f"epoch {epoch:2d}: train BCE {tr_bce:.2f} | val BCE {va_bce:.2f} | val MSE {va_mse:.5f} | "
              f"{dt:.2f}s{'  <- best' if is_best else ''}")
        with open(out / "history.csv", "w", newline="") as f:          # full history, rewritten every epoch
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        if args.patience is not None and since_best >= args.patience:
            stopped_early = True
            print(f"early stopping: no validation improvement for {args.patience} epochs")
            break

    # run summary
    best_row = min(history[1:], key=lambda h: h["val_bce"])   # the best epoch
    summary = {
        "model": "ConvAutoencoder", "latent_dim": args.latent, "parameters": n_params,
        "seed": args.seed, "batch_size": args.batch_size, "epochs": args.epochs, "optimizer": "Adam",
        "patience": args.patience, "epochs_run": len(history) - 1, "stopped_early": stopped_early,
        "lr": args.lr, "loss": "BCE summed over 784 pixels, mean over images (nats/image)",
        "initial_val_bce": history[0]["val_bce"], "best_epoch": best_row["epoch"], "best_val_bce": best_row["val_bce"],
        "best_val_mse_per_pixel": best_row["val_mse"], "final_val_bce": history[-1]["val_bce"],
        "mean_epoch_time_s": round(sum(h["epoch_time_s"] for h in history[1:]) / (len(history) - 1), 3),
        "split": split_facts, "test_set_used": False,   # written down: the test set was NOT used
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    make_figures(out, history, data, args, device)
    print(f"best epoch {best_row['epoch']}: val BCE {best_row['val_bce']} (initial {history[0]['val_bce']}) -> {out}")


def make_figures(out, history, data, args, device):
    """Save the loss curves and the validation images with their reconstructions by the best checkpoint."""
    import matplotlib
    matplotlib.use("Agg")   # draw to files, no window
    import matplotlib.pyplot as plt

    # 1) loss curves (end-of-epoch evaluation of train and validation sets)
    ep = [h["epoch"] for h in history[1:]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ep, [h["train_bce"] for h in history[1:]], "o-", ms=3, label="Training")
    ax.plot(ep, [h["val_bce"] for h in history[1:]], "o-", ms=3, label="Validation")
    b = min(history[1:], key=lambda h: h["val_bce"])
    ax.axvline(b["epoch"], color="gray", ls="--", lw=1)   # dashed line at the best epoch
    ax.annotate(f"best val {b['val_bce']:.2f} (epoch {b['epoch']})", (b["epoch"], b["val_bce"]),
                textcoords="offset points", xytext=(-150, 25), fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction loss (BCE, nats per image)")
    ax.set_title(f"Autoencoder (latent {args.latent}): reconstruction loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=200)
    plt.close(fig)

    # 2) the same validation images and their reconstructions by the best checkpoint
    model = ConvAutoencoder(args.latent).to(device)
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True)["model"])   # load the best model
    model.eval()
    xva, yva = data["val"]
    idx = []                                         # first two validation images of each class (fixed choice)
    for c in range(10):
        idx += (yva == c).nonzero().flatten()[:2].tolist()
    x = xva[idx]
    with torch.no_grad():
        x_hat = model(x)                             # rebuild them
    fig, axes = plt.subplots(4, 10, figsize=(12, 5.4))
    for k in range(20):
        col, pair = k // 2, k % 2
        for row, img in ((2 * pair, x[k]), (2 * pair + 1, x_hat[k])):
            a = axes[row, col]
            a.imshow(img.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if row == 0:
                a.set_title(CLASSES[col], fontsize=9)
    for row, name in enumerate(["Original", "Reconstruction", "Original", "Reconstruction"]):
        axes[row, 0].set_ylabel(name, fontsize=9)
    fig.suptitle(f"Validation images (rows 1, 3) and autoencoder reconstructions (rows 2, 4), latent {args.latent}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "reconstructions.png", dpi=200)
    plt.close(fig)
    (out / "reconstruction_indices.json").write_text(json.dumps(
        {"val_positions": idx, "train60k_indices": data["val_idx"][idx].tolist()}, indent=1))


def main():
    """Parse the command line and train one run (see the usage at the top of the file)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latent", type=int, default=16)          # size of the code z
    ap.add_argument("--epochs", type=int, default=30)          # maximum epochs (we used 80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)          # Adam learning rate 0.001
    ap.add_argument("--seed", type=int, default=42)            # 42, 123 or 2026
    ap.add_argument("--patience", type=int, default=None,
                    help="early stopping: stop after this many epochs without validation improvement")
    ap.add_argument("--out", default=None, help="output folder (default Milestone2/results/ae_latent<L>_seed<S>)")
    args = ap.parse_args()
    if args.out is None:
        args.out = str((M2_DIR / "results" / f"ae_latent{args.latent}_seed{args.seed}").relative_to(REPO))
    train(args)


if __name__ == "__main__":
    main()
