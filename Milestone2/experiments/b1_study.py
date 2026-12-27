"""Part B.1 study tables and figures: architecture comparison and reconstruction-loss comparison (latent 16).

Runs (seeds 42, 123, 2026; batch 128, Adam 1e-3, at most 80 epochs, patience 10, Milestone 1 split):
    architecture study : conv / mlp / deepconv, all trained with BCE
    loss study         : conv trained with BCE / MSE / L1
conv + BCE + seed 42 is the existing run results/ae_latent16_seed42_es80 (reuse verified bit-identical,
see results/b1/reuse_check.json); all other runs are in results/b1/.

Every run is evaluated from its best checkpoint (chosen by its own validation training loss) on the full
validation set with the same common metrics: BCE per image (nats), MSE per pixel, MAE per pixel; also per-class
MSE. Training losses of different scales are never compared directly. Mean ± sample std (ddof = 1) over seeds.

Outputs in results/b1/study/: b1_runs.csv, b1_summary.csv, b1_tables.md, b1_results.json and separate figures.
The test set is not used.

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/b1_study.py
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from ae_b1 import ARCHS, evaluate_all, run_dir  # noqa: E402
from common import CLASSES, M2_DIR, check_split, get_device, load_data  # noqa: E402

R = M2_DIR / "results"
OUT = R / "b1" / "study"
SEEDS = (42, 123, 2026)
ARCH_STUDY = [("conv", "bce"), ("mlp", "bce"), ("deepconv", "bce")]
LOSS_STUDY = [("conv", "bce"), ("conv", "mse"), ("conv", "l1")]
INDEX_FILE = R / "ae_latent16_seed42" / "reconstruction_indices.json"
LABEL = {("conv", "bce"): "conv (BCE)", ("mlp", "bce"): "fully connected (BCE)", ("deepconv", "bce"): "deeper conv (BCE)",
         ("conv", "mse"): "conv (MSE)", ("conv", "l1"): "conv (L1)"}


def directory(arch, loss, seed):
    """Result folder of one B.1 run (the conv/BCE seed-42 run is the reused baseline run)."""
    if (arch, loss, seed) == ("conv", "bce", 42):
        return R / "ae_latent16_seed42_es80"            # reused, verified identical
    return run_dir(arch, loss, seed)


def load_run(arch, loss, seed, device):
    """Load one B.1 run: its model at the best checkpoint, summary and history."""
    d = directory(arch, loss, seed)
    s = json.loads((d / "summary.json").read_text())
    ck = torch.load(d / "best.pt", weights_only=False)
    m = ARCHS[arch](16).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    hist = list(csv.DictReader(open(d / "history.csv")))
    return d, s, ck, m, hist


@torch.no_grad()
def per_class_mse(model, x, y):
    """Mean squared error per pixel for each of the 10 classes."""
    out = torch.cat([model(x[i:i + 2000]) for i in range(0, len(x), 2000)])
    err = (out - x).pow(2).flatten(1).mean(1)
    return [float(err[y == c].mean()) for c in range(10)]


def ms(vals, d):
    """Format values as 'mean ± sample std' over the seeds."""
    return f"{st.mean(vals):.{d}f} ± {st.stdev(vals):.{d}f}"


def main():
    """Part B.1: compare architectures (conv / MLP / deeper conv) and losses (BCE / MSE / L1) on common validation metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    check_split(data)
    xva, yva = data["val"]

    runs, models42, curves = [], {}, {}
    for arch, loss in dict.fromkeys(ARCH_STUDY + LOSS_STUDY):
        for seed in SEEDS:
            d, s, ck, m, hist = load_run(arch, loss, seed, device)
            ev = evaluate_all(m, xva, loss)
            runs.append(dict(arch=arch, loss=loss, seed=seed, directory=str(d.relative_to(M2_DIR)),
                             best_epoch=ck["epoch"], epochs_run=s["epochs_run"],
                             reached_epoch_cap=s["epochs_run"] == 80 and not s["stopped_early"],
                             parameters=s["parameters"], time_per_epoch_s=s["mean_epoch_time_s"],
                             val_bce=round(ev["bce"], 4), val_mse=round(ev["mse"], 6), val_mae=round(ev["mae"], 6),
                             val_own_loss=round(ev["obj"], 4),
                             per_class_mse=[round(v, 6) for v in per_class_mse(m, xva, yva)]))
            curves[(arch, loss, seed)] = {k: [float(h[k]) for h in hist[1:]] for k in ("val_bce", "val_mse")}
            if seed == 42:
                models42[(arch, loss)] = m

    with open(OUT / "b1_runs.csv", "w", newline="") as f:
        cols = [k for k in runs[0] if k != "per_class_mse"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        w.writerows([{k: r[k] for k in cols} for r in runs])

    def group(arch, loss):
        """The 3 seed runs of one (architecture, loss) pair."""
        return [r for r in runs if r["arch"] == arch and r["loss"] == loss]

    summary, md = [], []
    for title, study in (("Architecture comparison (all trained with BCE)", ARCH_STUDY),
                         ("Reconstruction-loss comparison (conv architecture)", LOSS_STUDY)):
        md += [f"### {title}", "",
               "| Model | Parameters | Best epoch | Epochs trained | Time/epoch (s) | Val BCE (nats/image) | Val MSE/pixel | Val MAE/pixel |",
               "|---|---|---|---|---|---|---|---|"]
        for arch, loss in study:
            g = group(arch, loss)
            row = dict(study=title.split(" (")[0], model=LABEL[(arch, loss)], arch=arch, loss=loss, parameters=g[0]["parameters"],
                       best_epoch=ms([r["best_epoch"] for r in g], 1), epochs_trained=ms([r["epochs_run"] for r in g], 1),
                       seeds_reaching_cap=sum(r["reached_epoch_cap"] for r in g),
                       time_per_epoch_s=ms([r["time_per_epoch_s"] for r in g], 3),
                       val_bce=ms([r["val_bce"] for r in g], 2), val_mse=ms([r["val_mse"] for r in g], 5),
                       val_mae=ms([r["val_mae"] for r in g], 5))
            summary.append(row)
            md.append(f"| {row['model']} | {row['parameters']:,} | {row['best_epoch']} | {row['epochs_trained']} "
                      f"(cap reached {row['seeds_reaching_cap']}/3) | {row['time_per_epoch_s']} | {row['val_bce']} | "
                      f"{row['val_mse']} | {row['val_mae']} |")
        md.append("")
    md.append("Mean ± sample standard deviation over seeds 42, 123 and 2026. All metrics are computed on the full "
              "validation set from each run's best checkpoint (chosen by its own validation training loss).")
    with open(OUT / "b1_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    (OUT / "b1_tables.md").write_text("\n".join(md) + "\n")
    (OUT / "b1_results.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    print("\n".join(md))

    # --- figures, one graph per file
    cols = {("conv", "bce"): "#4C72B0", ("mlp", "bce"): "#DD8452", ("deepconv", "bce"): "#55A868",
            ("conv", "mse"): "#C44E52", ("conv", "l1"): "#8172B3"}
    for prefix, study in (("arch", ARCH_STUDY), ("loss", LOSS_STUDY)):
        for key, ylabel in (("val_bce", "Validation BCE (nats per image)"), ("val_mse", "Validation MSE per pixel"),
                            ("val_mae", "Validation MAE per pixel")):
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for i, (arch, loss) in enumerate(study):
                v = [r[key] for r in group(arch, loss)]
                ax.bar(i, st.mean(v), yerr=st.stdev(v), color=cols[(arch, loss)], alpha=0.8, capsize=6)
                ax.scatter([i] * 3, v, color="black", s=12, zorder=3)
            ax.set_xticks(range(3), [LABEL[k] for k in study])
            lo = min(r[key] for k in study for r in group(*k)); hi = max(r[key] for k in study for r in group(*k))
            ax.set_ylim(lo - 0.25 * (hi - lo) - 1e-9, hi + 0.25 * (hi - lo) + 1e-9)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{'Architecture' if prefix == 'arch' else 'Training loss'}: {ylabel.lower()}\n"
                         "(best checkpoints; bar = mean, error bar = std, dots = seeds 42/123/2026)", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout(); fig.savefig(OUT / f"{prefix}_{key}.png", dpi=200); plt.close(fig)

        for key, ylabel in (("val_mse", "Validation MSE per pixel"), ("val_bce", "Validation BCE (nats per image)")):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for arch, loss in study:
                cs = [curves[(arch, loss, s)][key] for s in SEEDS]
                n = min(len(c) for c in cs)
                mean = [st.mean(c[e] for c in cs) for e in range(n)]
                sd = [st.stdev(c[e] for c in cs) for e in range(n)]
                ep = list(range(1, n + 1))
                ax.plot(ep, mean, color=cols[(arch, loss)], label=LABEL[(arch, loss)])
                ax.fill_between(ep, [m_ - s_ for m_, s_ in zip(mean, sd)], [m_ + s_ for m_, s_ in zip(mean, sd)],
                                color=cols[(arch, loss)], alpha=0.2)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_yscale("log")
            ax.set_title(f"{'Architecture' if prefix == 'arch' else 'Training loss'}: {ylabel.lower()} per epoch\n"
                         "(mean ± std over 3 seeds, log scale; 80-epoch cap)", fontsize=10)
            ax.grid(alpha=0.3); ax.legend()
            fig.tight_layout(); fig.savefig(OUT / f"{prefix}_curve_{key}.png", dpi=200); plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        wdt = 0.27
        for i, (arch, loss) in enumerate(study):
            pcs = [r["per_class_mse"] for r in group(arch, loss)]
            ax.bar([c + (i - 1) * wdt for c in range(10)], [st.mean(p[c] for p in pcs) for c in range(10)], wdt,
                   yerr=[st.stdev(p[c] for p in pcs) for c in range(10)], color=cols[(arch, loss)], label=LABEL[(arch, loss)],
                   capsize=2)
        ax.set_xticks(range(10), CLASSES, rotation=30, ha="right")
        ax.set_ylabel("Validation MSE per pixel")
        ax.set_title(f"{'Architecture' if prefix == 'arch' else 'Training loss'}: validation MSE per class "
                     "(mean ± std over 3 seeds; labels used only for this breakdown)", fontsize=10)
        ax.grid(axis="y", alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / f"{prefix}_per_class_mse.png", dpi=200); plt.close(fig)

        # fixed-image reconstructions (seed 42 models)
        idx = json.loads(INDEX_FILE.read_text())["val_positions"]
        x = xva[idx]
        with torch.no_grad():
            recs = [models42[k](x) for k in study]
        names = ["Original"] + [LABEL[k] for k in study]
        fig, axes = plt.subplots(8, 10, figsize=(12, 10.6))
        for k in range(20):
            col, pair = k // 2, k % 2
            for j, img in enumerate([x[k]] + [r[k] for r in recs]):
                a = axes[4 * pair + j, col]
                a.imshow(img.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([])
                if 4 * pair + j == 0:
                    a.set_title(CLASSES[col], fontsize=9)
        for r_ in range(8):
            axes[r_, 0].set_ylabel(names[r_ % 4], fontsize=8)
        fig.suptitle(f"{'Architecture' if prefix == 'arch' else 'Training loss'} comparison: the same 20 validation images "
                     "and their reconstructions (seed 42 best checkpoints, latent 16)", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / f"{prefix}_reconstructions.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
