"""Checks for the Part B.2 analysis (beta study and three-seed latent table).

Usage (from the repository root, after b2_study.py):
    .venv/bin/python Milestone2/checks/checks_b2.py [--before <sha256 list of results/ made before this stage>]

Checks:
  - split file hash, and the split hash / test_set_used flag in every run summary;
  - run settings in every best.pt config (latent, seed, batch 128, lr 0.001, max 80, patience 10, beta);
  - result counts: 9 beta-study runs (3 betas x 3 seeds) and 18 latent-table runs (3 sizes x 2 models x 3 seeds),
    every directory complete, and the study tables contain exactly those runs;
  - checkpoint reloads reproduce the logged best row; best.pt epoch = argmin of the logged validation objective;
    epochs logged = epochs_run; cap status;
  - logged objective = BCE + beta * KL in every history row of every VAE run;
  - metric reductions: BCE / MSE / KL / beta weighting against explicit float64 per-image computation;
  - generated images from fixed prior draws lie in [0, 1];
  - reuse records; test set unused; earlier results byte-identical.
-> results/b2/checks_b2.json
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
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from b2_study import BETAS, DIMS, OUT_B, OUT_L, SEEDS, ae_dir, fixed_draws, vae_dir  # noqa: E402
from common import M2_DIR, SPLIT_FILE, SPLIT_SHA256, check_split, get_device, load_data, sha256  # noqa: E402

R = M2_DIR / "results"


def main():
    """Run the Part B.2 checks (KL-weight runs, three-seed table, earlier results unchanged)."""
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

    vae_runs = {(16, b, s) for b in BETAS for s in SEEDS} | {(L, 1.0, s) for L in DIMS for s in SEEDS}
    ae_runs = {(L, s) for L in DIMS for s in SEEDS}
    record("result counts", len(vae_runs) == 9 + 6 and len(ae_runs) == 9,
           f"{len(vae_runs)} distinct VAE runs (9 beta-study incl. 3 latent-16 beta-1 shared with the latent table, "
           f"+ 6 at latent 2/64) and {len(ae_runs)} AE runs -> 9 beta-study runs, 18 latent-table runs")

    for L, beta, seed in sorted(vae_runs):
        d = vae_dir(L, seed, beta)
        tag = f"VAE latent {L} beta {beta:g} seed {seed}"
        need = ["best.pt", "history.csv", "summary.json", "kl_per_dim.json", "fixed_latents.pt", "samples/best.pt"]
        missing = [f for f in need if not (d / f).exists()]
        s = json.loads((d / "summary.json").read_text())
        ck = torch.load(d / "best.pt", weights_only=False)
        c = ck["config"]
        cfg = (c["latent"] == L and c["seed"] == seed and c["batch_size"] == 128 and c["lr"] == 0.001 and c["epochs"] == 80
               and c["patience"] == 10 and c.get("beta", 1.0) == beta and s.get("beta", 1.0) == beta)
        record(f"{tag}: settings", not missing and cfg and s["split"]["split_sha256"] == SPLIT_SHA256 and s["test_set_used"] is False,
               f"{d.relative_to(M2_DIR)}: files complete; latent {L}, seed {seed}, batch 128, lr 0.001, max 80, patience 10, "
               f"beta {c.get('beta', '1 (pre-beta run, default)')}; split ok; test unused")
        h = list(csv.DictReader(open(d / "history.csv")))
        best = min(h[1:], key=lambda r: float(r["val_total"]))
        m = vaem.ConvVAE(L).to(device); m.load_state_dict(ck["model"])
        ev = vaem.evaluate(m, xva, beta=beta)
        same = all(abs(ev[k] - float(best[f"val_{k}"])) < 1e-3 for k in ("total", "bce", "kl", "bce_mean_z")) \
            and abs(ev["mse_mean_z"] - float(best["val_mse_mean_z"])) < 1e-6
        tot = max(abs(float(r["val_total"]) - float(r["val_bce"]) - beta * float(r["val_kl"])) for r in h)
        tot_tr = max(abs(float(r["train_total"]) - float(r["train_bce"]) - beta * float(r["train_kl"])) for r in h)
        with torch.no_grad():
            g = m.sample(fixed_draws(L).to(device))
        record(f"{tag}: checkpoint, objective, samples",
               same and ck["epoch"] == int(best["epoch"]) and s["epochs_run"] == len(h) - 1 and max(tot, tot_tr) < 5e-4
               and 0 <= float(g.min()) and float(g.max()) <= 1,
               f"best.pt epoch {ck['epoch']} = argmin logged val objective; reload reproduces logged total/BCE/KL/BCE(μ)/MSE; "
               f"{s['epochs_run']} epochs (cap reached: {s['epochs_run'] == 80 and not s['stopped_early']}); "
               f"max |total - (BCE + {beta:g}·KL)| = {max(tot, tot_tr):.5f} over {len(h)} rows x train/val; "
               f"64 fixed-draw samples in [{float(g.min()):.4f}, {float(g.max()):.4f}]")

    for L, seed in sorted(ae_runs):
        d = ae_dir(L, seed)
        tag = f"AE latent {L} seed {seed}"
        s = json.loads((d / "summary.json").read_text())
        ck = torch.load(d / "best.pt", weights_only=False)
        c = ck["config"]
        cfg = (c["latent"] == L and c["seed"] == seed and c["batch_size"] == 128 and c["lr"] == 0.001 and c["epochs"] == 80
               and c["patience"] == 10 and c.get("arch", "conv") == "conv" and c.get("loss", "bce") == "bce")
        h = list(csv.DictReader(open(d / "history.csv")))
        best = min(h[1:], key=lambda r: float(r["val_bce"]))
        m = ae.ConvAutoencoder(L).to(device); m.load_state_dict(ck["model"])
        b, mse = ae.evaluate(m, xva)
        record(f"{tag}: settings and checkpoint",
               cfg and s["split"]["split_sha256"] == SPLIT_SHA256 and s["test_set_used"] is False and ck["epoch"] == int(best["epoch"])
               and abs(b - float(best["val_bce"])) < 1e-3 and abs(mse - float(best["val_mse"])) < 1e-6 and s["epochs_run"] == len(h) - 1,
               f"{d.relative_to(M2_DIR)}: conv AE, BCE, latent {L}, seed {seed}, batch 128, lr 0.001, max 80, patience 10; split ok; "
               f"best epoch {ck['epoch']}, reload BCE {b:.4f} MSE {mse:.6f} = history; {s['epochs_run']} epochs "
               f"(cap reached: {s['epochs_run'] == 80 and not s['stopped_early']})")

    bt = json.loads((OUT_B / "beta_results.json").read_text())["runs"]
    lt = json.loads((OUT_L / "latent_results_3seeds.json").read_text())["runs"]
    record("tables contain exactly the expected runs",
           sorted((r["beta"], r["seed"]) for r in bt) == sorted((b, s) for b in BETAS for s in SEEDS)
           and sorted((r["latent_dim"], r["model"], r["seed"]) for r in lt) == sorted((L, mo, s) for L in DIMS for mo in ("AE", "VAE") for s in SEEDS),
           f"beta table {len(bt)} runs, latent table {len(lt)} runs; each (beta, seed) / (latent, model, seed) exactly once")

    # metric reductions on 100 validation images (untrained model, fixed noise), explicit float64
    x = xva[:100]
    torch.manual_seed(0)
    m = vaem.ConvVAE(16).to(device).eval()
    with torch.no_grad():
        mu, logvar = m.encode(x)
        x_hat = m.decode(mu + torch.exp(0.5 * logvar) * torch.randn_like(mu))
        p, t = x_hat.double(), x.double()
        bce_img = -(t * torch.log(p) + (1 - t) * torch.log(1 - p)).flatten(1).sum(1)
        kl_img = (-0.5 * (1 + logvar.double() - mu.double() ** 2 - logvar.double().exp())).sum(1)
        details = []
        good = True
        for beta in BETAS:
            tot, b, k = vaem.vae_loss(x_hat, x, mu, logvar, beta)
            mt, mb, mk = float((bce_img + beta * kl_img).mean()), float(bce_img.mean()), float(kl_img.mean())
            good &= abs(float(tot) - mt) / mt < 1e-4 and abs(float(b) - mb) / mb < 1e-4 and abs(float(k) - mk) / max(mk, 1e-9) < 1e-4
            details.append(f"beta {beta:g}: total {float(tot):.4f} vs {mt:.4f}")
        ev = vaem.evaluate(m, x, beta=2.0)
        x_mu = m.decode(mu).double()
        mse_manual = float(((x_mu - t) ** 2).sum() / (100 * 784))
        good &= abs(ev["mse_mean_z"] - mse_manual) / mse_manual < 1e-4 and abs(ev["total"] - (ev["bce"] + 2.0 * ev["kl"])) < 1e-3
    record("metric reductions", good,
           "BCE = per-image sum over 784 pixels then mean; KL = per-image sum over latent dims then mean; objective = "
           "BCE + beta·KL; MSE per pixel = total squared error / (images x 784): " + "; ".join(details)
           + f"; evaluate() MSE {ev['mse_mean_z']:.6f} vs {mse_manual:.6f}")

    record("test set unused", all('data["test"]' not in (M2_DIR / f).read_text() for f in ("models/vae.py", "models/autoencoder.py", "experiments/b2_study.py")),
           "vae.py, autoencoder.py and b2_study.py never read data['test']")
    rc = json.loads((R / "b2" / "reuse_check.json").read_text())
    v = rc["vae_latent16_seed42_es80 (beta = 1)"]
    a = [rc[k] for k in rc if k.startswith("b1/")]
    record("reused runs verified",
           v["best_pt_weights_identical"] and v["best_val_identical"] and [f for f, s in v["files_identical"].items() if not s] == ["history.csv"]
           and all(r["history_identical"] and r["best_pt_weights_identical"] for r in a),
           "beta-1 seed-42 VAE: re-run with the current vae.py gives identical weights, samples, KL per dim and losses "
           "(history.csv differs only in wall-clock epoch_time_s); B.1 conv/BCE seeds 123/2026 = autoencoder.py runs exactly")

    if args.before:
        before = dict(line.split()[::-1] for line in Path(args.before).read_text().splitlines())
        changed = [p for p in before if hashlib.sha256((R / p).read_bytes()).hexdigest() != before[p]]
        record("earlier results unchanged", not changed, f"{len(before)} files from earlier stages, changed: {changed or 'none'}")

    (R / "b2" / "checks_b2.json").write_text(json.dumps(res, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
