"""Part B.1 studies: autoencoder architecture and reconstruction loss (latent 16).

Architectures (all: latent 16, ReLU hidden layers, sigmoid output 1x28x28, no batch norm / dropout):
    conv     : the existing ConvAutoencoder (autoencoder.py): Conv(32, s2) -> Conv(64, s2) -> Linear 3136->16;
               decoder Linear 16->3136 -> ConvT(32, s2) -> ConvT(1, s2)                         141,073 parameters
    mlp      : fully connected: 784 -> 256 -> 128 -> 16; decoder 16 -> 128 -> 256 -> 784              472,608 parameters
    deepconv : conv with one extra stride-1 3x3 convolution per stage: Conv(32, s2) -> Conv(32, s1) -> Conv(64, s2)
               -> Conv(64, s1) -> Linear 3136->16; decoder Linear 16->3136 -> Conv(64, s1) -> ConvT(32, s2)
               -> Conv(32, s1) -> ConvT(1, s2)                                                     233,425 parameters

Training losses (each summed over the 784 pixels, averaged over the images):
    bce : binary cross-entropy (nats per image)  -- identical to autoencoder.py
    mse : squared error
    l1  : absolute error
The best checkpoint is the epoch with the lowest validation value of the run's own training loss.

Common evaluation metrics, logged every epoch on the full training and validation sets and used to compare runs:
    BCE per image (nats, sum over pixels / mean over images), MSE per pixel, MAE per pixel.

Training procedure is the same as autoencoder.py (seed -> weights and batch order, Adam, batch 128,
deterministic cuDNN); for --arch conv --loss bce it reproduces autoencoder.py step for step.
The test set is not used.

Usage (from the repository root):
    .venv/bin/python Milestone2/models/ae_b1.py --arch mlp --loss bce --seed 123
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

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from autoencoder import ConvAutoencoder  # noqa: E402   (reuse the baseline model, unchanged)
from common import M2_DIR, REPO, check_split, get_device, load_data, set_determinism  # noqa: E402


class MLPAutoencoder(nn.Module):
    """Fully connected AE: 784 -> 256 -> 128 -> L -> 128 -> 256 -> 784 (no convolutions)."""
    # only Linear layers, no convolutions
    def __init__(self, latent_dim=16):
        """Build the fully connected encoder and decoder (decoder ends in sigmoid)."""
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Flatten(),                       # 1 x 28 x 28 image -> 784 numbers in a row
            nn.Linear(784, 256), nn.ReLU(),     # 784 -> 256
            nn.Linear(256, 128), nn.ReLU(),     # 256 -> 128
            nn.Linear(128, latent_dim),         # 128 -> 16 = the code z
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),   # 16 -> 128
            nn.Linear(128, 256), nn.ReLU(),          # 128 -> 256
            nn.Linear(256, 784), nn.Sigmoid(),       # 256 -> 784 pixels, each in 0..1
            nn.Unflatten(1, (1, 28, 28)),            # 784 -> back to an image 1 x 28 x 28
        )

    def encode(self, x):
        """Image batch -> latent codes (N, L)."""
        return self.encoder(x)

    def decode(self, z):
        """Latent codes -> images (N, 1, 28, 28) in [0, 1]."""
        return self.decoder(z)

    def forward(self, x):
        """Encode, then decode."""
        return self.decode(self.encode(x))


class DeepConvAutoencoder(nn.Module):
    """Deeper conv AE: the baseline plus an extra stride-1 convolution after each resolution change (4 extra layers)."""
    # ConvAutoencoder + 4 extra stride-1 convs (size unchanged)
    def __init__(self, latent_dim=16):
        """Build the deeper encoder and the mirrored decoder."""
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),           # 32 x 14 x 14
            nn.Conv2d(32, 32, 3, stride=1, padding=1), nn.ReLU(),          # 32 x 14 x 14 (extra)
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),          # 64 x 7 x 7
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(),          # 64 x 7 x 7 (extra)
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(),                              # 64 x 7 x 7 (extra)
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),   # 32 x 14 x 14
            nn.Conv2d(32, 32, 3, stride=1, padding=1), nn.ReLU(),                              # 32 x 14 x 14 (extra)
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),               # 1 x 28 x 28
            nn.Sigmoid(),
        )

    def encode(self, x):
        """Image batch -> latent codes (N, L)."""
        return self.encoder(x)

    def decode(self, z):
        """Latent codes -> images in [0, 1]."""
        return self.decoder(z)

    def forward(self, x):
        """Encode, then decode."""
        return self.decode(self.encode(x))


# --arch / --loss name -> model class / loss function
ARCHS = {"conv": ConvAutoencoder, "mlp": MLPAutoencoder, "deepconv": DeepConvAutoencoder}
LOSS_FN = {"bce": F.binary_cross_entropy, "mse": F.mse_loss, "l1": F.l1_loss}


def train_loss(name, x_hat, x):
    """Training loss: summed over the 784 pixels, averaged over the images."""
    return LOSS_FN[name](x_hat, x, reduction="sum") / x.shape[0]


@torch.no_grad()
def evaluate_all(model, x, loss, bs=2000):
    """Common metrics: BCE per image, MSE per pixel, MAE per pixel; plus the run's own objective per image."""
    # every model gets all 3 metrics, whatever loss it trained with
    model.eval()
    bce = sse = sae = 0.0   # sse = sum of squared errors, sae = sum of absolute errors
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        out = model(xb)
        bce += F.binary_cross_entropy(out, xb, reduction="sum").item()
        sse += F.mse_loss(out, xb, reduction="sum").item()
        sae += F.l1_loss(out, xb, reduction="sum").item()
    n = len(x)
    m = {"bce": bce / n, "mse": sse / (n * 784), "mae": sae / (n * 784)}   # the 3 common metrics
    # obj = this run's own loss (for early stopping)
    m["obj"] = {"bce": bce / n, "mse": sse / n, "l1": sae / n}[loss]
    return m


def sync(device):
    """Wait for the GPU to finish, so the epoch times are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(args):
    """Train one B.1 variant (architecture x loss) with early stopping on its own validation loss.

    BCE, MSE and MAE are always measured on validation so the variants can be compared.
    """
    device = get_device()
    out = Path(args.out)
    out = out if out.is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    split_facts = check_split(data)
    xtr, xva = data["train"][0], data["val"][0]

    set_determinism(args.seed)
    model = ARCHS[args.arch](args.latent).to(device)        # build the chosen architecture
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    order = torch.Generator().manual_seed(args.seed)
    n_params = sum(p.numel() for p in model.parameters())

    def row(epoch, run, tr, va, dt, is_best):
        """One history.csv row with the training objective and all validation metrics."""
        return dict(epoch=epoch, train_obj_running=round(run, 4) if run is not None else "",
                    train_obj=round(tr["obj"], 4), train_bce=round(tr["bce"], 4), train_mse=round(tr["mse"], 6),
                    train_mae=round(tr["mae"], 6), val_obj=round(va["obj"], 4), val_bce=round(va["bce"], 4),
                    val_mse=round(va["mse"], 6), val_mae=round(va["mae"], 6),
                    epoch_time_s=round(dt, 3) if dt is not None else "", is_best=int(is_best))

    # epoch 0 = before training
    tr, va = evaluate_all(model, xtr, args.loss), evaluate_all(model, xva, args.loss)
    history = [row(0, None, tr, va, None, False)]
    best, since_best, stopped_early = math.inf, 0, False
    # One epoch = one pass over the 48,000 training images in a new random order (seeded)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=order).to(device)
        running = torch.zeros((), device=device)
        sync(device); t0 = time.perf_counter()
        for i in range(0, len(xtr), args.batch_size):
            xb = xtr[perm[i:i + args.batch_size]]
            loss = train_loss(args.loss, model(xb), xb)   # the chosen loss (bce / mse / l1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.detach() * len(xb)
        sync(device); dt = time.perf_counter() - t0
        run = running.item() / len(xtr)
        tr, va = evaluate_all(model, xtr, args.loss), evaluate_all(model, xva, args.loss)
        if not all(math.isfinite(v) for v in [run, *tr.values(), *va.values()]):
            raise RuntimeError(f"non-finite value at epoch {epoch}")
        # Early stopping on the validation value of the loss this run is trained with
        is_best = va["obj"] < best
        since_best = 0 if is_best else since_best + 1
        if is_best:
            best = va["obj"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": va, "config": vars(args)}, out / "best.pt")
        history.append(row(epoch, run, tr, va, dt, is_best))
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        print(f"epoch {epoch:2d}: val {args.loss} {va['obj']:.3f} | val BCE {va['bce']:.2f} MSE {va['mse']:.5f} "
              f"MAE {va['mae']:.5f} | {dt:.2f}s{'  <- best' if is_best else ''}")
        if args.patience is not None and since_best >= args.patience:
            stopped_early = True
            print(f"early stopping: no validation improvement for {args.patience} epochs")
            break

    # summary of the run
    b = min(history[1:], key=lambda h: h["val_obj"])
    epochs_run = len(history) - 1
    summary = {
        "arch": args.arch, "loss": args.loss, "latent_dim": args.latent, "parameters": n_params, "seed": args.seed,
        "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience, "optimizer": "Adam",
        "lr": args.lr, "epochs_run": epochs_run, "stopped_early": stopped_early,
        "reached_epoch_cap": epochs_run == args.epochs and not stopped_early,   # True = ran all 80 epochs
        "loss_definition": f"{args.loss} summed over 784 pixels, mean over images",
        "selection": f"lowest validation {args.loss} (the run's own training loss)",
        "best_epoch": b["epoch"],
        "best_val": {k: b[k] for k in ("val_obj", "val_bce", "val_mse", "val_mae")},
        "mean_epoch_time_s": round(sum(h["epoch_time_s"] for h in history[1:]) / epochs_run, 3),
        "split": split_facts, "test_set_used": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(),
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"best epoch {b['epoch']} of {epochs_run}: val {args.loss} {b['val_obj']}, BCE {b['val_bce']}, "
          f"MSE {b['val_mse']}, MAE {b['val_mae']} -> {out}")


def run_dir(arch, loss, seed, latent=16, epochs=80):
    """Result folder of one B.1 run."""
    return M2_DIR / "results" / "b1" / f"ae_{arch}_{loss}_latent{latent}_seed{seed}_es{epochs}"


def main():
    """Parse the command line and train one run."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", choices=ARCHS, default="conv")     # conv / mlp / deepconv
    ap.add_argument("--loss", choices=LOSS_FN, default="bce")    # bce / mse / l1
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80, help="maximum number of epochs")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="default Milestone2/results/b1/ae_<arch>_<loss>_latent<L>_seed<S>_es<E>")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(run_dir(args.arch, args.loss, args.seed, args.latent, args.epochs).relative_to(REPO))
    train(args)


if __name__ == "__main__":
    main()
