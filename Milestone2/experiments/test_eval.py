"""One-time test-set evaluation of the frozen checkpoints in results/final/selection_record.json.

For each configuration (ae16, vae16, ae64) and seed (42, 123, 2026):
  - read best.pt as bytes, check its sha256 against the selection record, and load the model from exactly those bytes;
  - evaluate on the 10,000-image Fashion-MNIST test set:
        reconstruction BCE per image  = sum over 784 pixels, mean over images (nats)
        MSE per pixel, MAE per pixel  = total squared / absolute error / (images x 784)
    AE: from its deterministic reconstruction. VAE: from the deterministic reconstruction decoded at z = mu,
    plus, separately, the objective terms with z sampled using a fixed noise generator (seed 1234, as in validation):
        sampled-z BCE, KL (sum over latent dims, mean over images), BCE + KL.
No training, no checkpoint selection. The script refuses to run if the selection record changed or if test results
already exist. -> results/final/test_results_per_seed.csv, test_results.json, test_summary.md

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/test_eval.py
"""
import csv
import datetime
import hashlib
import io
import json
import statistics as st
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from common import M2_DIR, SPLIT_SHA256, check_split, get_device, load_data, sha256  # noqa: E402

OUT = M2_DIR / "results" / "final"
RECORD = OUT / "selection_record.json"
RECORD_SHA256 = "bd9e62b71693e8ca8764d13b5e4d1e5282c40058c0d0d772eaff758c79ff196c"   # hash at freezing time


def load_frozen(cfg_key, cfg, seed, device):
    """Load one frozen checkpoint after checking its SHA-256 against the selection record."""
    c = cfg["checkpoints"][str(seed)]
    raw = (M2_DIR / c["checkpoint"]).read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    if h != c["best_pt_sha256"]:
        raise RuntimeError(f"{c['checkpoint']}: sha256 {h} differs from the frozen record")
    ck = torch.load(io.BytesIO(raw), weights_only=False)
    m = (vaem.ConvVAE if cfg_key == "vae16" else ae.ConvAutoencoder)(cfg["latent_dim"]).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck, h


@torch.no_grad()
def evaluate_frozen(model, x, is_vae, bs=2000):
    """Metrics defined in the module docstring; identical batching and noise to the validation evaluation."""
    model.eval()
    n = len(x)
    bce = sse = sae = 0.0
    for i in range(0, n, bs):
        xb = x[i:i + bs]
        out = model.decode(model.encode(xb)[0]) if is_vae else model(xb)
        bce += F.binary_cross_entropy(out, xb, reduction="sum").item()
        sse += F.mse_loss(out, xb, reduction="sum").item()
        sae += F.l1_loss(out, xb, reduction="sum").item()
    res = {"recon_bce": bce / n, "mse_per_pixel": sse / (n * 784), "mae_per_pixel": sae / (n * 784)}
    if is_vae:
        v = vaem.evaluate(model, x, bs=bs, beta=1.0)          # fixed noise generator, seed vaem.EVAL_NOISE_SEED
        res.update(sampled_bce=v["bce"], kl=v["kl"], bce_plus_kl=v["total"], active_dims=v["active_dims"],
                   check_bce_mean_z=v["bce_mean_z"], check_mse_mean_z=v["mse_mean_z"])
    return res


def main():
    """Evaluate every frozen checkpoint once on the 10,000 test images and save the results (refuses to run twice)."""
    if (OUT / "test_results.json").exists():
        sys.exit("test results already exist; the frozen checkpoints are evaluated only once.")
    if sha256(RECORD) != RECORD_SHA256:
        sys.exit("selection_record.json changed after freezing; refusing to evaluate.")
    rec = json.loads(RECORD.read_text())
    device = get_device()
    data = load_data(device)
    facts = check_split(data)
    assert facts["split_sha256"] == SPLIT_SHA256 == rec["split_sha256"]
    # The test images are used here for the first and only time
    xte = data["test"][0]
    assert len(xte) == 10000

    # Evaluate the 3 configurations x 3 seeds, each checkpoint once
    rows = []
    for key, cfg in rec["configurations"].items():
        for seed in rec["seeds"]:
            m, ck, h = load_frozen(key, cfg, seed, device)
            r = evaluate_frozen(m, xte, key == "vae16")
            rows.append(dict(config=key, role=cfg["role"], latent_dim=cfg["latent_dim"], seed=seed,
                             checkpoint=cfg["checkpoints"][str(seed)]["checkpoint"], best_pt_sha256=h, best_epoch=ck["epoch"],
                             **{k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}))
            print(f"{key} seed {seed}: " + ", ".join(f"{k} {v}" for k, v in rows[-1].items() if k not in ("role", "checkpoint", "best_pt_sha256")))

    fields = ["config", "role", "latent_dim", "seed", "checkpoint", "best_pt_sha256", "best_epoch", "recon_bce", "mse_per_pixel",
              "mae_per_pixel", "sampled_bce", "kl", "bce_plus_kl", "active_dims", "check_bce_mean_z", "check_mse_mean_z"]
    with open(OUT / "test_results_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)

    # Mean ± sample std over the 3 seeds for each configuration
    ms = lambda v, d: f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"
    summary = {}
    for key, cfg in rec["configurations"].items():
        g = [r for r in rows if r["config"] == key]
        s = {"role": cfg["role"], "recon_bce": ms([r["recon_bce"] for r in g], 2), "mse_per_pixel": ms([r["mse_per_pixel"] for r in g], 5),
             "mae_per_pixel": ms([r["mae_per_pixel"] for r in g], 5)}
        if key == "vae16":
            s.update(sampled_bce=ms([r["sampled_bce"] for r in g], 2), kl=ms([r["kl"] for r in g], 2),
                     bce_plus_kl=ms([r["bce_plus_kl"] for r in g], 2), active_dims=[r["active_dims"] for r in g])
        summary[key] = s
    # Markdown summary of the results
    md = [f"# Test-set results of the frozen checkpoints ({datetime.date.today().isoformat()})", "",
          "10,000 test images; each frozen checkpoint evaluated once; mean ± sample std over seeds 42, 123, 2026. "
          "Results apply to these settings and the 80-epoch maximum; no model is claimed to have converged.", "",
          "## Matched latent-16 comparison", "",
          "| Model | Recon BCE (nats/image) | MSE/pixel | MAE/pixel |", "|---|---|---|---|",
          f"| Conv AE, latent 16 | {summary['ae16']['recon_bce']} | {summary['ae16']['mse_per_pixel']} | {summary['ae16']['mae_per_pixel']} |",
          f"| Conv VAE, latent 16, β = 1 (z = μ) | {summary['vae16']['recon_bce']} | {summary['vae16']['mse_per_pixel']} | {summary['vae16']['mae_per_pixel']} |",
          "", "VAE objective terms (sampled z, fixed evaluation noise seed 1234; not comparable with the AE's BCE):", "",
          "| Sampled-z BCE | KL | BCE + KL | Active dims |", "|---|---|---|---|",
          f"| {summary['vae16']['sampled_bce']} | {summary['vae16']['kl']} | {summary['vae16']['bce_plus_kl']} | "
          f"{'/'.join(map(str, summary['vae16']['active_dims']))} |",
          "", "## Higher-reconstruction AE (separate result)", "",
          "| Model | Recon BCE (nats/image) | MSE/pixel | MAE/pixel |", "|---|---|---|---|",
          f"| Conv AE, latent 64 | {summary['ae64']['recon_bce']} | {summary['ae64']['mse_per_pixel']} | {summary['ae64']['mae_per_pixel']} |",
          "", "Per-seed values: test_results_per_seed.csv."]
    (OUT / "test_summary.md").write_text("\n".join(md) + "\n")
    (OUT / "test_results.json").write_text(json.dumps({
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"), "selection_record_sha256": RECORD_SHA256,
        "n_test": len(xte), "eval_noise_seed": vaem.EVAL_NOISE_SEED, "rows": rows, "summary": summary}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
