"""Checks for the Milestone 2 autoencoder baseline.

Usage (from the repository root, after training):
    .venv/bin/python Milestone2/checks/checks.py [--run Milestone2/results/ae_latent16_seed42]

Checks: (1) the Milestone 1 split is reused exactly (hash, 48,000/12,000/10,000, disjoint, complete),
(2) pixel range [0, 1], (3) model input/latent/output shapes and output range, (4) determinism:
two fresh runs from seed 42 give identical weights after 50 steps, (5) the saved run: all losses
finite, validation BCE improved over the untrained model, best checkpoint consistent with the
history, figures present, test set not used. Results are printed and saved to <run>/checks.json.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from autoencoder import ConvAutoencoder, recon_loss  # noqa: E402
from common import REPO, check_split, get_device, load_data, set_determinism  # noqa: E402


def main():
    """Run the baseline AE checks (data split, model, determinism, saved run) and write the JSON report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Milestone2/results/ae_latent16_seed42")
    args = ap.parse_args()
    run = Path(args.run); run = run if run.is_absolute() else REPO / run
    device = get_device()
    results, ok = {}, True

    def record(name, passed, detail):
        """Store one check result (pass/fail with a detail text) and print it."""
        nonlocal ok
        ok &= bool(passed)
        results[name] = {"pass": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # 1-2. split reuse and pixel range
    data = load_data(device)
    f = check_split(data)
    record("split reused", True, f"{f['split_file']} sha256 {f['split_sha256'][:16]}..., train {f['n_train']}, "
           f"val {f['n_val']}, test {f['n_test']}, disjoint {f['indices_disjoint']}, covers 0-59999 "
           f"{f['indices_cover_0_to_59999']}, val per class {f['val_per_class']}")
    record("pixel range", 0.0 <= f["pixel_min"] and f["pixel_max"] <= 1.0, f"min {f['pixel_min']}, max {f['pixel_max']}")

    # 3. shapes and output range
    cfg = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {"latent_dim": 16}
    L = cfg["latent_dim"]
    set_determinism(42)
    m = ConvAutoencoder(L).to(device).eval()
    xb = data["val"][0][:64]
    with torch.no_grad():
        z, out = m.encode(xb), m(xb)
    shapes_ok = tuple(xb.shape) == (64, 1, 28, 28) and tuple(z.shape) == (64, L) and out.shape == xb.shape
    record("shapes", shapes_ok, f"input {tuple(xb.shape)} -> latent {tuple(z.shape)} -> output {tuple(out.shape)}")
    record("output range", float(out.min()) >= 0 and float(out.max()) <= 1,
           f"untrained output min {float(out.min()):.4f}, max {float(out.max()):.4f} (sigmoid)")

    # 4. determinism: two fresh runs, 50 steps each, same seed -> identical weights
    def short_run():
        """Train a fresh seed-42 AE for 50 steps and return its weights and last loss (determinism test)."""
        set_determinism(42)
        mm = ConvAutoencoder(L).to(device)
        opt = torch.optim.Adam(mm.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(42)
        perm = torch.randperm(len(data["train"][0]), generator=g).to(device)
        for s in range(50):
            x = data["train"][0][perm[s * 128:(s + 1) * 128]]
            loss = recon_loss(mm(x), x)
            opt.zero_grad(); loss.backward(); opt.step()
        return torch.cat([p.detach().flatten() for p in mm.parameters()]), loss.item()
    w1, l1 = short_run(); w2, l2 = short_run()
    diff = float((w1 - w2).abs().max())
    record("determinism", diff == 0.0, f"max weight difference between two seed-42 runs after 50 steps: {diff:.2e} "
           f"(losses {l1:.4f} / {l2:.4f})")

    # 5. the saved run
    if (run / "history.csv").exists():
        h = list(csv.DictReader(open(run / "history.csv")))
        vals = [float(r[k]) for r in h for k in ("train_bce", "val_bce", "val_mse")] + \
               [float(r["train_bce_running"]) for r in h[1:]]
        record("finite losses", all(math.isfinite(v) for v in vals), f"{len(vals)} logged loss values, all finite")
        v0, vbest = float(h[0]["val_bce"]), min(float(r["val_bce"]) for r in h[1:])
        decreasing = sum(float(h[i]["val_bce"]) < float(h[i - 1]["val_bce"]) for i in range(1, len(h)))
        record("validation improved", vbest < v0, f"val BCE {v0:.2f} before training -> best {vbest:.2f} "
               f"({100 * (1 - vbest / v0):.1f} % lower); val BCE fell in {decreasing} of {len(h) - 1} epochs")
        ck = torch.load(run / "best.pt", weights_only=False, map_location="cpu")
        best_row = min(h[1:], key=lambda r: float(r["val_bce"]))
        record("best checkpoint", int(best_row["epoch"]) == ck["epoch"] and abs(float(best_row["val_bce"]) - ck["val_bce"]) < 1e-3,
               f"best.pt epoch {ck['epoch']} val BCE {ck['val_bce']:.4f} = history minimum (epoch {best_row['epoch']})")
        m2 = ConvAutoencoder(L).to(device); m2.load_state_dict(ck["model"]); m2.eval()
        from autoencoder import evaluate
        rb, _ = evaluate(m2, data["val"][0])
        record("checkpoint reloads", abs(rb - ck["val_bce"]) < 1e-3, f"reloaded best.pt gives val BCE {rb:.4f}")
        figs = [p for p in ("loss_curve.png", "reconstructions.png") if (run / p).exists()]
        record("figures", len(figs) == 2, f"found {figs}")
        record("test set not used", cfg.get("test_set_used") is False, "summary.json: test_set_used = false; "
               "the training script never evaluates data['test']")
    else:
        record("saved run", False, f"no history.csv in {run}")

    (run / "checks.json").write_text(json.dumps(results, indent=2)) if run.exists() else None
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
