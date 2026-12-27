"""
CSE473 Phase One - figures and tables from the CSV results of phase1.py.

Usage:
    python make_plots.py            # reads results/,       writes figures/
    python make_plots.py --smoke    # reads results_smoke/, writes figures_smoke/

Each figure is made only if its study has been run, so you can call this
script at any time.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"]
LABEL = {"sgd": "SGD", "momentum": "SGD + Momentum", "nesterov": "Nesterov",
         "adagrad": "Adagrad", "rmsprop": "RMSProp", "adam": "Adam"}
COLOR = {"sgd": "#4C72B0", "momentum": "#DD8452", "nesterov": "#55A868",
         "adagrad": "#C44E52", "rmsprop": "#8172B3", "adam": "#937860"}

# Same fonts and light grid for every figure
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 11, "figure.dpi": 100, "axes.grid": True,
                     "grid.alpha": 0.3})


def load_study(res, study):
    """Read one study's summary.csv and per-epoch histories; None if the study was not run."""
    f = res / study / "summary.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["history"] = [pd.read_csv(res / study / r) for r in df["run_file"]]
    return df


def save(fig, out, name):
    """Save a figure as PNG (200 dpi) and close it."""
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print(f"  saved {out / name}")


def fig_lr(df, out):
    """Figure 1: final validation loss against learning rate for each optimizer (log-log)."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for opt in OPTIMIZERS:
        d = df[df.optimizer == opt].sort_values("lr")
        ok, bad = d[d.diverged == 0], d[d.diverged == 1]
        ax.plot(ok.lr, ok.final_val_loss, "o-", color=COLOR[opt], label=LABEL[opt])
        if len(bad):
            ax.plot(bad.lr, [df.final_val_loss.max()] * len(bad), "x", color=COLOR[opt],
                    markersize=11, markeredgewidth=2)
    # Loss of random guessing over 10 classes = ln 10
    ax.axhline(2.3026, color="gray", linestyle="--", linewidth=1)
    ax.text(df.lr.min(), 2.3026 * 1.08, "random guessing (ln 10 = 2.30)", color="gray", fontsize=10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Learning rate (log scale)")
    ax.set_ylabel("Validation loss after training (log scale)")
    ax.set_title("Learning-rate sensitivity  (x = diverged)")
    ax.legend()
    save(fig, out, "fig1_lr_sensitivity.png")


def curves(ax, histories, col, color, label):
    """Plot mean curve over runs (seeds) with a +/- 1 std band."""
    h = pd.concat([x.set_index("epoch")[col] for x in histories], axis=1)
    m, s = h.mean(axis=1), h.std(axis=1).fillna(0)
    ax.plot(m.index, m, color=color, label=label, linewidth=2)
    ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.15)


def fig_main(df, out):
    """Figures 2a-2c (mean ± std curves over seeds) and the main comparison table."""
    for col, ylabel, name in [("train_loss", "Training loss", "fig2a_main_train_loss.png"),
                              ("val_loss", "Validation loss", "fig2b_main_val_loss.png"),
                              ("val_acc", "Validation accuracy", "fig2c_main_val_acc.png")]:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for opt in OPTIMIZERS:
            d = df[df.optimizer == opt]
            if len(d):
                curves(ax, list(d.history), col, COLOR[opt],
                       f"{LABEL[opt]} (lr={d.lr.iloc[0]:g})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} - mean ± std over {df.seed.nunique()} seeds")
        ax.legend()
        save(fig, out, name)

    # summary table: mean ± std over seeds
    def ms(x, digits=4, pct=False):
        """Format a column as 'mean ± std' (population std); pct=True converts to %."""
        x = pd.to_numeric(x, errors="coerce").dropna()
        if pct:
            x = x * 100
        if len(x) == 0:
            return "-"
        return f"{x.mean():.{digits}f} ± {x.std(ddof=0):.{digits}f}"

    rows = []
    for opt in OPTIMIZERS:
        d = df[df.optimizer == opt]
        if not len(d):
            continue
        rows.append({
            "Optimizer": LABEL[opt], "LR": f"{d.lr.iloc[0]:g}",
            "Val acc (%)": ms(d.final_val_acc, 2, True),
            "Test acc (%)": ms(d.test_acc, 2, True),
            "Final train loss": ms(d.final_train_loss),
            "Final val loss": ms(d.final_val_loss),
            "Best val loss (epoch)": f"{d.best_val_loss.mean():.4f} ({d.best_epoch.mean():.0f})",
            "Epochs to 85%": ms(d.epoch_to_85, 1),
            "Stability (std last 5)": ms(d.stability_std_last5),
            "Time/epoch (s)": ms(d.mean_epoch_time_s, 2),
            "Extra memory/weight": int(d.extra_floats_per_weight.iloc[0]),
            "Diverged runs": int(d.diverged.sum()),
        })
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table_main_comparison.csv", index=False)
    print(f"  saved {out / 'table_main_comparison.csv'}")
    print(table.to_string(index=False))


def fig_momentum(df, out):
    """Figure 3: validation loss for each momentum value (Momentum, Nesterov, Adam beta1)."""
    opts = [o for o in ["momentum", "nesterov", "adam"] if o in set(df.optimizer)]
    fig, axes = plt.subplots(1, len(opts), figsize=(5.5 * len(opts), 5), sharey=True)
    axes = [axes] if len(opts) == 1 else axes
    for ax, opt in zip(axes, opts):
        d = df[df.optimizer == opt]
        key, sym = ("beta1", "β₁") if opt == "adam" else ("momentum", "β")
        for _, r in d.sort_values(key).iterrows():
            ax.plot(r.history.epoch, r.history.val_loss, linewidth=2, label=f"{sym} = {r[key]:g}")
        ax.set_title(LABEL[opt])
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")   # log scale so one exploding run does not flatten the others
        ax.legend()
    axes[0].set_ylabel("Validation loss (log scale)")
    save(fig, out, "fig3_momentum.png")


def fig_adaptive(df, out):
    """Figure 4: effective step size (left) and validation loss (right) of the adaptive settings."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for _, r in df.iterrows():
        lab = {"adagrad": "Adagrad", "rmsprop": f"RMSProp ρ={r.rho:g}",
               "adam": f"Adam β₂={r.beta2:g}"}[r.optimizer]
        a1.plot(r.history.epoch, r.history.effective_lr, linewidth=2, label=lab)
        a2.plot(r.history.epoch, r.history.val_loss, linewidth=2, label=lab)
    a1.set_yscale("log")
    a1.set_title("Effective step size per weight (median)")
    a1.set_ylabel("lr / (√accumulated g² + ε)")
    a2.set_title("Validation loss")
    a2.set_ylabel("Validation loss")
    for a in (a1, a2):
        a.set_xlabel("Epoch")
        a.legend()
    save(fig, out, "fig4_adaptive.png")


def fig_batch(df, out):
    """Figure 5: final validation accuracy and time per epoch against batch size."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for opt in OPTIMIZERS:
        d = df[df.optimizer == opt].sort_values("batch_size")
        if not len(d):
            continue
        a1.plot(d.batch_size, d.final_val_acc * 100, "o-", color=COLOR[opt], label=LABEL[opt])
        a2.plot(d.batch_size, d.mean_epoch_time_s, "o-", color=COLOR[opt], label=LABEL[opt])
    for a, t, y in [(a1, "Final validation accuracy", "Accuracy (%)"),
                    (a2, "Training time per epoch", "Seconds")]:
        a.set_xscale("log", base=2)
        a.set_xticks([32, 128, 512], ["32", "128", "512"])
        a.set_xlabel("Batch size")
        a.set_ylabel(y)
        a.set_title(t)
        a.legend()
    save(fig, out, "fig5_batch_size.png")


def fig_activation(df, out):
    """Figure 6: validation loss with tanh (solid) and ELU (dashed) for SGD and Adam."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in df.iterrows():
        tag = f"  (DIVERGED at epoch {int(r.epochs_run)})" if r.diverged else ""
        ax.plot(r.history.epoch, r.history.val_loss, linewidth=2, marker="o" if r.diverged else None,
                linestyle="-" if r.act == "tanh" else "--", color=COLOR[r.optimizer],
                label=f"{LABEL[r.optimizer]} - {r.act}{tag}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("tanh vs ELU: does the activation change the optimizer gap?")
    ax.legend()
    save(fig, out, "fig6_activation.png")


def main():
    """Make every figure whose study has results; skip the studies that were not run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    res = ROOT / ("results_smoke" if args.smoke else "results")
    out = ROOT / ("figures_smoke" if args.smoke else "figures")

    for study, fn in [("lr", fig_lr), ("main", fig_main), ("momentum", fig_momentum),
                      ("adaptive", fig_adaptive), ("batch", fig_batch),
                      ("activation", fig_activation)]:
        df = load_study(res, study)
        if df is None:
            print(f"[{study}] not run yet - skipped")
            continue
        print(f"[{study}]")
        fn(df, out)


if __name__ == "__main__":
    main()
