"""Checks for the Part B.1 studies (architecture and reconstruction loss, latent 16, seeds 42/123/2026).

Usage (from the repository root, after b1_study.py):
    .venv/bin/python Milestone2/checks/checks_b1.py [--before <sha256 list of results/ made before this stage>]

Checks: split hash (file and every run's summary); every run directory complete and its saved configuration
matching the study settings; checkpoint reloads reproduce the logged best validation values; history bookkeeping
(epochs run, best epoch); metric calculations against an explicit per-pixel computation; the training-loss
reductions; the test set unused; the reused conv/BCE/seed-42 run documented; earlier results byte-identical.
-> results/b1/study/checks_b1.json
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from ae_b1 import ARCHS, evaluate_all, train_loss  # noqa: E402
from b1_study import ARCH_STUDY, LOSS_STUDY, SEEDS, directory  # noqa: E402
from common import M2_DIR, SPLIT_FILE, SPLIT_SHA256, check_split, get_device, load_data, sha256  # noqa: E402

R = M2_DIR / "results"


def main():
    """Run the Part B.1 checks (planned runs, settings, metric recomputation, earlier results unchanged)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default=None)
    args = ap.parse_args()
    device = get_device()
    res, ok = {}, True

    def record(name, passed, detail):
        """Store one check result (pass/fail with a detail text) and print it."""
        nonlocal ok
        ok &= bool(passed)
        res[name] = {"pass": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    data = load_data(device)
    check_split(data)
    xva = data["val"][0]
    record("split file", sha256(SPLIT_FILE) == SPLIT_SHA256, f"{SPLIT_FILE.name} sha256 {SPLIT_SHA256[:16]}...")

    for arch, loss in dict.fromkeys(ARCH_STUDY + LOSS_STUDY):
        for seed in SEEDS:
            d = directory(arch, loss, seed)
            tag = f"{arch}/{loss}/seed {seed}"
            files = [f for f in ("best.pt", "history.csv", "summary.json", "train.log") if (d / f).exists()]
            s = json.loads((d / "summary.json").read_text())
            ck = torch.load(d / "best.pt", weights_only=False)
            c = ck["config"]
            reused = d.name == "ae_latent16_seed42_es80"
            cfg_ok = (c["latent"] == 16 and c["seed"] == seed and c["batch_size"] == 128 and c["lr"] == 0.001
                      and c["epochs"] == 80 and c["patience"] == 10
                      and (reused or (c["arch"] == arch and c["loss"] == loss)))
            record(f"{tag}: directory and settings", len(files) == 4 and cfg_ok and s["split"]["split_sha256"] == SPLIT_SHA256
                   and s["test_set_used"] is False,
                   f"{d.relative_to(M2_DIR)}{' (reused)' if reused else ''}: files {files}; latent 16, seed {seed}, batch 128, "
                   f"lr 0.001, max 80, patience 10; split sha256 ok; test unused")
            h = list(csv.DictReader(open(d / "history.csv")))
            key = "val_bce" if reused else "val_obj"
            best = min(h[1:], key=lambda r: float(r[key]))
            m = ARCHS[arch](16).to(device); m.load_state_dict(ck["model"])
            ev = evaluate_all(m, xva, loss)
            same = abs(ev["obj"] - float(best[key])) < 1e-3 and abs(ev["bce"] - float(best["val_bce"])) < 1e-3 \
                and abs(ev["mse"] - float(best["val_mse"])) < 1e-6 and (reused or abs(ev["mae"] - float(best["val_mae"])) < 1e-6)
            record(f"{tag}: checkpoint reload", same and ck["epoch"] == int(best["epoch"]) and s["epochs_run"] == len(h) - 1,
                   f"best.pt epoch {ck['epoch']} (= argmin of logged validation {loss}); reloaded val {loss} {ev['obj']:.4f}, "
                   f"BCE {ev['bce']:.4f}, MSE {ev['mse']:.6f}, MAE {ev['mae']:.6f} = history; {s['epochs_run']} epochs logged")

    # metric calculations and loss reductions on 100 validation images, against explicit per-pixel sums
    x = xva[:100]
    m = ARCHS["conv"](16).to(device).eval()
    with torch.no_grad():
        out = m(x)
        ev = evaluate_all(m, x, "mse")
        p = out.double(); t = x.double()
        bce_px = -(t * torch.log(p) + (1 - t) * torch.log(1 - p))
        manual = {"bce": float(bce_px.sum() / 100), "mse": float(((p - t) ** 2).sum() / (100 * 784)),
                  "mae": float((p - t).abs().sum() / (100 * 784))}
        losses = {k: float(train_loss(k, out, x)) for k in ("bce", "mse", "l1")}
        manual_losses = {"bce": float(bce_px.flatten(1).sum(1).mean()), "mse": float(((p - t) ** 2).flatten(1).sum(1).mean()),
                         "l1": float((p - t).abs().flatten(1).sum(1).mean())}
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-12)
    record("common metrics", all(rel(ev[k], manual[k]) < 1e-4 for k in manual),
           f"BCE/image {ev['bce']:.4f} vs {manual['bce']:.4f}; MSE/pixel {ev['mse']:.6f} vs {manual['mse']:.6f}; "
           f"MAE/pixel {ev['mae']:.6f} vs {manual['mae']:.6f} (explicit float64 sums)")
    record("training-loss reductions", all(rel(losses[k], manual_losses[k]) < 1e-4 for k in losses) and rel(ev["obj"], losses["mse"]) < 1e-4,
           "each loss = per-image sum over 784 pixels, then mean over images: " +
           ", ".join(f"{k} {losses[k]:.4f} vs {manual_losses[k]:.4f}" for k in losses))
    record("test set unused", 'data["test"]' not in (M2_DIR / "models" / "ae_b1.py").read_text()
           and 'data["test"]' not in (M2_DIR / "experiments" / "b1_study.py").read_text(), "ae_b1.py and b1_study.py never read data['test']")
    rc = json.loads((R / "b1" / "reuse_check.json").read_text())
    record("reused run documented", "bit-identical" in rc["verification"], rc["verification"][:120] + "...")

    if args.before:
        before = dict(line.split()[::-1] for line in Path(args.before).read_text().splitlines())
        changed = [p for p in before if hashlib.sha256((R / p).read_bytes()).hexdigest() != before[p]]
        record("earlier results unchanged", not changed, f"{len(before)} files from earlier stages, changed: {changed or 'none'}")

    (R / "b1" / "study").mkdir(parents=True, exist_ok=True)
    (R / "b1" / "study" / "checks_b1.json").write_text(json.dumps(res, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
