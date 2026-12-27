"""Checks for the latent-dimensionality study (AE and VAE at latent sizes 2, 16, 64).

Usage (from the repository root, after latent_study.py):
    .venv/bin/python Milestone2/checks/checks_latent.py [--before <sha256 list of results/ made before this stage>]

Checks per run: latent size in the summary, in the checkpoint's weight shapes and in the encoder output;
the Milestone 1 split hash; checkpoint reload reproduces the logged best validation values; loss reductions
(BCE = per-image pixel sum, then mean over images; KL = per-image sum over latent dims, then mean; logged
total = BCE + KL in every epoch); generated images in [0, 1]; whether the 80-epoch cap was reached; test set
unused. Optionally verifies that results from earlier stages are byte-identical. -> results/latent_study/checks_latent.json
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
from common import M2_DIR, SPLIT_SHA256, check_split, get_device, load_data, sha256  # noqa: E402
from common import SPLIT_FILE  # noqa: E402

R = M2_DIR / "results"
DIMS = (2, 16, 64)


def main():
    """Run the latent-size study checks (settings, reloads, table recomputation, earlier results unchanged)."""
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

    cap = {}
    for L in DIMS:
        for kind in ("ae", "vae"):
            d = R / f"{kind}_latent{L}_seed42_es80"
            s = json.loads((d / "summary.json").read_text())
            ck = torch.load(d / "best.pt", weights_only=False)
            sd = ck["model"]
            if kind == "ae":
                m = ae.ConvAutoencoder(L).to(device); m.load_state_dict(sd); m.eval()
                shapes = (tuple(sd["encoder.5.weight"].shape), tuple(sd["decoder.0.weight"].shape))
                with torch.no_grad():
                    zdim = m.encode(xva[:8]).shape[1]
                exp_shapes = ((L, 3136), (3136, L))
            else:
                m = vaem.ConvVAE(L).to(device); m.load_state_dict(sd); m.eval()
                shapes = (tuple(sd["fc_mu.weight"].shape), tuple(sd["fc_logvar.weight"].shape), tuple(sd["decoder.0.weight"].shape))
                with torch.no_grad():
                    zdim = m.encode(xva[:8])[0].shape[1]
                exp_shapes = ((L, 3136), (L, 3136), (3136, L))
            tag = f"{kind.upper()} latent {L}"
            record(f"{tag}: dimension", s["latent_dim"] == L and shapes == exp_shapes and zdim == L,
                   f"summary {s['latent_dim']}, weight shapes {shapes}, encoder output {zdim}")
            record(f"{tag}: split hash", s["split"]["split_sha256"] == SPLIT_SHA256 and s["test_set_used"] is False,
                   f"summary split sha256 {s['split']['split_sha256'][:16]}..., test_set_used {s['test_set_used']}")
            h = list(csv.DictReader(open(d / "history.csv")))
            if kind == "ae":
                best = min(h[1:], key=lambda r: float(r["val_bce"]))
                b, mse = ae.evaluate(m, xva)
                same = abs(b - float(best["val_bce"])) < 1e-3 and abs(mse - float(best["val_mse"])) < 1e-6
                detail = f"best.pt epoch {ck['epoch']} -> val BCE {b:.4f}, MSE {mse:.6f}; history {best['val_bce']}, {best['val_mse']}"
            else:
                best = min(h[1:], key=lambda r: float(r["val_total"]))
                e = vaem.evaluate(m, xva)
                same = all(abs(e[a] - float(best[c])) < 1e-3 for a, c in (("total", "val_total"), ("bce", "val_bce"),
                           ("kl", "val_kl"), ("bce_mean_z", "val_bce_mean_z"))) and abs(e["mse_mean_z"] - float(best["val_mse_mean_z"])) < 1e-6
                detail = (f"best.pt epoch {ck['epoch']} -> val total {e['total']:.4f} (BCE {e['bce']:.4f} + KL {e['kl']:.4f}), "
                          f"z=mu BCE {e['bce_mean_z']:.4f}, MSE {e['mse_mean_z']:.6f} = history")
                # logged total = BCE + KL for every epoch and split
                diffs = [abs(float(r[f"{p}_total"]) - float(r[f"{p}_bce"]) - float(r[f"{p}_kl"])) for r in h for p in ("train", "val")]
                record(f"{tag}: logged total = BCE + KL", max(diffs) < 2e-3, f"max |total - BCE - KL| over {len(diffs)} entries "
                       f"{max(diffs):.4f} (rounding to 4 decimals)")
                # generated images in [0, 1]
                z = torch.randn(256, L, generator=torch.Generator().manual_seed(vaem.SAMPLE_SEED)).to(device)
                g = m.sample(z)
                record(f"{tag}: generated range", float(g.min()) >= 0 and float(g.max()) <= 1 and g.shape[1:] == (1, 28, 28),
                       f"256 prior samples: shape {tuple(g.shape[1:])}, values [{float(g.min()):.4f}, {float(g.max()):.4f}]")
            record(f"{tag}: checkpoint reload", same and ck["epoch"] == int(best["epoch"]), detail)
            cap[tag] = {"epochs_run": s["epochs_run"], "stopped_early": s["stopped_early"],
                        "reached_epoch_cap": s["epochs_run"] == 80 and not s["stopped_early"], "best_epoch": ck["epoch"]}
            print(f"       {tag}: epochs run {s['epochs_run']}, stopped early {s['stopped_early']}, "
                  f"reached 80-epoch cap {cap[tag]['reached_epoch_cap']}, best epoch {ck['epoch']}")

    # loss reductions, checked against an explicit per-image computation
    x = xva[:100]
    m = vaem.ConvVAE(16).to(device); m.eval()
    with torch.no_grad():
        mu, logvar = m.encode(x)
        xh = m.decode(mu)
        total, bce, kl = vaem.vae_loss(xh, x, mu, logvar)
        bce_manual = F.binary_cross_entropy(xh, x, reduction="none").flatten(1).sum(1).mean()
        kl_manual = torch.stack([(-0.5 * (1 + logvar[i] - mu[i] ** 2 - logvar[i].exp())).sum() for i in range(100)]).mean()
        ae_bce = ae.recon_loss(xh, x)
    record("loss reductions", torch.allclose(bce, bce_manual) and torch.allclose(ae_bce, bce_manual) and torch.allclose(kl, kl_manual)
           and torch.allclose(total, bce + kl),
           f"BCE {float(bce):.4f} = mean over images of per-image pixel sums {float(bce_manual):.4f} (AE function "
           f"{float(ae_bce):.4f}); KL {float(kl):.4f} = mean of per-image sums over latent dims {float(kl_manual):.4f}; total = BCE + KL")
    res["epoch_cap"] = cap

    if args.before:
        before = dict(line.split()[::-1] for line in Path(args.before).read_text().splitlines())
        now = {p: hashlib.sha256((R / p).read_bytes()).hexdigest() for p in before}
        changed = [p for p in before if now[p] != before[p]]
        record("earlier results unchanged", not changed, f"{len(before)} files from earlier stages, changed: {changed or 'none'}")

    (R / "latent_study").mkdir(exist_ok=True)
    (R / "latent_study" / "checks_latent.json").write_text(json.dumps(res, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
