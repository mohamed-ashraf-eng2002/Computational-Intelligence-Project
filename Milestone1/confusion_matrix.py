"""
Confusion matrices and per-class metrics for the Milestone 1 final comparison.

Milestone 1 saved the training curves but not the trained weights. This script
rebuilds the 18 final models (6 optimizers x seeds 42/123/2026, 30 epochs) with
exactly the same recipe as Milestone1/phase1.py: the same saved initial weights,
the same train/validation split, the same batch order, the same optimizer code
and the same deterministic settings. Nothing is tuned or changed.

Every replayed run is checked against the recorded history in
Milestone1/results/main/<run>.csv (train/val loss and accuracy at every epoch)
and against the recorded test accuracy in summary.csv. Only if they match are
the confusion matrix, precision, recall and F1 computed on the test set.

Added after the Milestone 1 submission, at the TA's request. It only reads the
existing results and artifacts and writes to results/confusion/.

Usage (from the repository root):
    .venv/bin/python Milestone1/confusion_matrix.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

M1 = Path(__file__).resolve().parent
sys.path.insert(0, str(M1))
import phase1 as p1  # noqa: E402  (the training code, imported unchanged)

# If Fashion-MNIST was already downloaded for Milestone 2 (same files), reuse it.
M2_DATA = M1.parent / "Milestone2" / "data"
if not (p1.DATA_DIR / "FashionMNIST" / "raw").exists() and (M2_DATA / "FashionMNIST" / "raw").exists():
    p1.DATA_DIR = M2_DATA

OUT = M1 / "results" / "confusion"   # where the results of this script go
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEEDS = [42, 123, 2026]
EPOCHS = 30
TOL = 2e-5           # recorded values are rounded to 5 decimals
LABEL = {"sgd": "SGD", "momentum": "Momentum", "nesterov": "Nesterov",
         "adagrad": "Adagrad", "rmsprop": "RMSProp", "adam": "Adam"}


def replay(opt_name, lr, seed, data, device):
    """Same steps as phase1.train_run (main study); returns history and the model."""
    # same training loop as phase1.train_run
    cfg = dict(p1.DEFAULT)
    p1.set_determinism(seed)
    model = p1.AllConvNet(cfg["act"]).to(device)
    model.load_state_dict(p1.initial_weights(seed, cfg["act"]))      # the SAME saved starting weights
    opt = p1.make_optimizer(opt_name, list(model.parameters()), lr, cfg)
    order_gen = torch.Generator().manual_seed(seed)                  # the SAME batch order
    x, y = data["train"]
    xv, yv = data["val"]
    n, bs = len(x), cfg["batch_size"]
    hist = []
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(n, generator=order_gen).to(device)
        model.train()
        run_loss = torch.zeros((), device=device)
        run_correct = torch.zeros((), device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = x[idx], y[idx]
            out = model(xb)                     # guess
            loss = F.cross_entropy(out, yb)     # how wrong
            opt.zero_grad()                     # clear
            loss.backward()                     # gradients
            opt.step()                          # update
            run_loss += loss.detach() * len(idx)
            run_correct += (out.argmax(1) == yb).sum()
        val_loss, val_acc = p1.evaluate(model, xv, yv)
        # to compare with the recorded CSV
        hist.append(dict(epoch=epoch, train_loss=run_loss.item() / n,
                         train_acc=run_correct.item() / n,
                         val_loss=val_loss, val_acc=val_acc))
    return hist, model   # the numbers of every epoch + the trained model


@torch.no_grad()
def predict(model, x, bs=2000):
    """Predicted class (argmax of the scores) for every image in x, in batches."""
    model.eval()
    return torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)]).cpu().numpy()


def confusion(y_true, y_pred, k=10):
    """10 x 10 count matrix: entry [t, p] = images of true class t predicted as p."""
    cm = np.zeros((k, k), dtype=np.int64)    # start with a 10 x 10 table of zeros
    # +1 at [true class, predicted class] for every image
    np.add.at(cm, (y_true, y_pred), 1)
    return cm                                   # rows = true class, columns = predicted class


def metrics(cm):
    """Accuracy and per-class / macro precision, recall and F1 from a confusion matrix."""
    tp = np.diag(cm).astype(float)   # the diagonal = correct guesses of each class
    # precision = correct / column total (predicted as that class)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    # recall = correct / row total (really that class)
    recall = tp / cm.sum(1)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    # macro = average over the 10 classes
    return dict(accuracy=tp.sum() / cm.sum(), precision=precision, recall=recall, f1=f1,
                macro_precision=precision.mean(), macro_recall=recall.mean(), macro_f1=f1.mean())


def main():
    """Replay the 18 runs, check them against the recorded results, then save all metrics."""
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = p1.load_data(device)                          # same data and split as Milestone 1
    y_test = data["test"][1].cpu().numpy()               # the true classes of the 10,000 test images
    best_lr = json.load(open(M1 / "artifacts" / "best_lr.json"))   # the learning rates chosen in Study 1
    # recorded results
    summary = {r["run"]: r for r in csv.DictReader(open(M1 / "results" / "main" / "summary.csv"))}

    runs, preds, all_ok = [], {}, True
    for seed in SEEDS:                                   # 3 seeds
        for opt_name in p1.OPTIMIZERS:                   # x 6 optimizers = 18 runs
            lr = float(best_lr[opt_name])
            name = p1.run_name(opt_name, lr, p1.DEFAULT, seed)
            rec_summary = summary[name]                                                  # old summary row
            recorded = list(csv.DictReader(open(M1 / "results" / "main" / f"{name}.csv")))   # old per-epoch numbers
            print(f"replaying {name} ...", flush=True)
            hist, model = replay(opt_name, lr, seed, data, device)                       # retrain

            # max difference vs the recorded history
            max_diff = max(abs(h[k] - float(r[k])) for h, r in zip(hist, recorded)
                           for k in ("train_loss", "train_acc", "val_loss", "val_acc"))
            pred = predict(model, data["test"][0])     # guesses on the test images
            cm = confusion(y_test, pred)               # the confusion matrix
            m = metrics(cm)
            test_diff = abs(m["accuracy"] - float(rec_summary["test_acc"]))   # test accuracy must match too
            ok = len(hist) == len(recorded) and max_diff <= TOL and test_diff <= TOL
            all_ok &= ok
            print(f"  history max |diff| {max_diff:.2e} | test acc {m['accuracy']:.4f} "
                  f"(recorded {rec_summary['test_acc']}) -> {'MATCH' if ok else 'MISMATCH'}", flush=True)
            preds[name] = pred.astype(np.int8)
            runs.append(dict(run=name, optimizer=opt_name, lr=lr, seed=seed,
                             history_max_abs_diff=max_diff, recorded_test_acc=float(rec_summary["test_acc"]),
                             replayed_test_acc=float(m["accuracy"]), matches_recorded=bool(ok),
                             confusion_matrix=cm.tolist(),
                             precision=m["precision"].tolist(), recall=m["recall"].tolist(),
                             f1=m["f1"].tolist(), macro_precision=float(m["macro_precision"]),
                             macro_recall=float(m["macro_recall"]), macro_f1=float(m["macro_f1"])))

    np.savez_compressed(OUT / "test_predictions.npz", y_test=y_test.astype(np.int8), **preds)
    json.dump(dict(classes=CLASSES, epochs=EPOCHS, seeds=SEEDS, tolerance=TOL,
                   all_runs_match_recorded=bool(all_ok), test_set="Fashion-MNIST test, 10,000 images",
                   runs=runs), open(OUT / "confusion_results.json", "w"), indent=1)
    report(runs)
    print("\nALL RUNS MATCH THE RECORDED MILESTONE 1 RESULTS" if all_ok else "\nSOME RUNS DO NOT MATCH")


def report(runs):
    """Write the CSV / Markdown tables and the three figures from the per-run results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    opts = p1.OPTIMIZERS
    by = {(r["optimizer"], r["seed"]): r for r in runs}   # find a run by (optimizer, seed)

    # Table 1: overall metrics, mean +- std over 3 seeds (population std, as in the Milestone 1 report)
    rows = []
    for o in opts:
        rs = [by[(o, s)] for s in SEEDS]
        f = lambda k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs]))
        rows.append((o, *f("replayed_test_acc"), *f("macro_precision"), *f("macro_recall"), *f("macro_f1")))
    with open(OUT / "overall_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["optimizer", "accuracy_mean", "accuracy_std", "macro_precision_mean", "macro_precision_std",
                    "macro_recall_mean", "macro_recall_std", "macro_f1_mean", "macro_f1_std"])
        for r in rows:
            w.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])

    # Table 2: per-class precision / recall / F1, mean over 3 seeds
    with open(OUT / "per_class_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["optimizer", "class", "precision", "recall", "f1"])
        for o in opts:
            for c, cname in enumerate(CLASSES):
                vals = [np.mean([by[(o, s)][k][c] for s in SEEDS]) for k in ("precision", "recall", "f1")]
                w.writerow([o, cname] + [f"{v:.4f}" for v in vals])

    # The same tables as a Markdown file
    md = ["# Milestone 1 - test-set classification metrics (mean ± std over seeds 42/123/2026)", "",
          "| Optimizer | Accuracy | Macro precision | Macro recall | Macro F1 |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {LABEL[r[0]]} | {r[1]:.4f} ± {r[2]:.4f} | {r[3]:.4f} ± {r[4]:.4f} | "
                  f"{r[5]:.4f} ± {r[6]:.4f} | {r[7]:.4f} ± {r[8]:.4f} |")
    md += ["", "## Per-class F1 (mean over 3 seeds)", "",
           "| Class | " + " | ".join(LABEL[o] for o in opts) + " |", "|---|" + "---|" * len(opts)]
    for c, cname in enumerate(CLASSES):
        md.append(f"| {cname} | " + " | ".join(f"{np.mean([by[(o, s)]['f1'][c] for s in SEEDS]):.3f}"
                                               for o in opts) + " |")
    (OUT / "metrics_tables.md").write_text("\n".join(md) + "\n")

    def draw(ax, cm, title, normalise):
        """Draw one confusion matrix (counts, or rows divided by their total) with labels."""
        # normalise=True: divide each row by its total -> the diagonal shows recall (0..1)
        m = cm / cm.sum(1, keepdims=True) if normalise else cm
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalise else None)   # darker blue = bigger number
        thr = m.max() / 2
        for i in range(10):
            for j in range(10):
                txt = f"{m[i, j]:.2f}" if normalise else f"{m[i, j]}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if m[i, j] > thr else "black")
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(10), CLASSES, fontsize=7)
        ax.set_xlabel("Predicted class", fontsize=8)
        ax.set_ylabel("True class", fontsize=8)
        ax.set_title(title, fontsize=9)

    # Figure 1: one confusion matrix (counts) per optimizer, seed 42
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for ax, o in zip(axes.flat, opts):
        r = by[(o, 42)]
        draw(ax, np.array(r["confusion_matrix"]), f"{LABEL[o]} (lr {r['lr']:g}, seed 42) - "
             f"test acc {r['replayed_test_acc']:.4f}", False)
    fig.suptitle("Milestone 1 - test-set confusion matrices after 30 epochs (seed 42, counts)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices_seed42.png", dpi=150)
    plt.close(fig)

    # Figure 2: row-normalised (= recall per class), summed over the 3 seeds
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for ax, o in zip(axes.flat, opts):
        cm = sum(np.array(by[(o, s)]["confusion_matrix"]) for s in SEEDS)
        draw(ax, cm, f"{LABEL[o]} - 3 seeds pooled, row-normalised", True)
    fig.suptitle("Milestone 1 - confusion matrices normalised by true class (seeds 42/123/2026 pooled)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices_normalised_3seeds.png", dpi=150)
    plt.close(fig)

    # Figure 3: per-class F1 by optimizer
    fig, ax = plt.subplots(figsize=(12, 4.5))
    wdt = 0.13
    for k, o in enumerate(opts):
        mean = [np.mean([by[(o, s)]["f1"][c] for s in SEEDS]) for c in range(10)]
        ax.bar(np.arange(10) + (k - 2.5) * wdt, mean, wdt, label=LABEL[o])
    ax.set_xticks(range(10), CLASSES, rotation=20)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test F1 (mean of 3 seeds)")
    ax.set_title("Per-class F1 on the test set")
    ax.legend(ncol=6, fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "per_class_f1.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
