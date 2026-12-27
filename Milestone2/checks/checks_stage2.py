"""Stage-2 checks: extended AE (80 epochs max, patience 10) and VAE (latent 16).

Usage (from the repository root, after autoencoder.py, vae.py and compare.py have run):
    .venv/bin/python Milestone2/checks/checks_stage2.py

Checks the Milestone 1 split is still used, model shapes and output ranges, gradients through both VAE
latent heads (also from the reconstruction term alone, i.e. through the reparameterization), determinism,
finite losses in both histories, the early-stopping bookkeeping, checkpoint reloads, that the 30-epoch
baseline files are unchanged, and two review flags: near-zero KL / inactive latent dimensions, and
repetitive generated samples. Results: Milestone2/results/checks_stage2.json. The test set is not used.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from common import M2_DIR, SPLIT_SHA256, check_split, get_device, load_data, set_determinism  # noqa: E402

R = M2_DIR / "results"
AE_RUN, VAE_RUN, BASE = R / "ae_latent16_seed42_es80", R / "vae_latent16_seed42_es80", R / "ae_latent16_seed42"
BASELINE_SHA = {"best.pt": "b4521639e5953c14", "history.csv": "5248719659a5fa2a", "summary.json": "90ee71efdef906bd"}
KL_FLAG_NATS, ACTIVE_FLAG, DIVERSITY_FLAG = 1.0, 4, 0.5


def main():
    """Run the Stage 2 checks of the extended AE and the VAE and write the JSON report."""
    device = get_device()
    res, ok, flags = {}, True, []

    def record(name, passed, detail):
        """Store one check result (pass/fail with a detail text) and print it."""
        nonlocal ok
        ok &= bool(passed)
        res[name] = {"pass": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    def flag(name, raised, detail):
        """Store a warning for review (not a failure), e.g. near-zero KL or repetitive samples."""
        res[name] = {"flag_for_review": bool(raised), "detail": detail}
        if raised:
            flags.append(name)
        print(f"[{'FLAG' if raised else 'ok  '}] {name}: {detail}")

    # split
    data = load_data(device)
    f = check_split(data)
    sums = {n: json.loads((d / "summary.json").read_text()) for n, d in (("ae", AE_RUN), ("vae", VAE_RUN))}
    record("Milestone 1 split used", all(s["split"]["split_sha256"] == SPLIT_SHA256 for s in sums.values())
           and (f["n_train"], f["n_val"], f["n_test"]) == (48000, 12000, 10000),
           f"sha256 {SPLIT_SHA256[:16]}... in both runs' summaries; train/val/test {f['n_train']}/{f['n_val']}/{f['n_test']}")
    record("test set not used", all(s["test_set_used"] is False for s in sums.values()) and
           all("data[\"test\"]" not in (M2_DIR / p).read_text() for p in ("models/autoencoder.py", "models/vae.py", "experiments/compare.py")),
           "summaries say test_set_used = false; training/comparison code never reads data['test']")

    # baseline preserved
    cur = {k: hashlib.sha256((BASE / k).read_bytes()).hexdigest()[:16] for k in BASELINE_SHA}
    record("30-epoch baseline unchanged", cur == BASELINE_SHA, f"{cur}")

    # shapes, ranges, gradients
    xva = data["val"][0]
    xb = xva[:64]
    set_determinism(42)
    v = vaem.ConvVAE(16).to(device)
    mu, logvar = v.encode(xb)
    z = v.reparameterize(mu, logvar)
    out = v.decode(z)
    gen = v.sample(torch.randn(8, 16, device=device))
    record("VAE shapes", tuple(mu.shape) == tuple(logvar.shape) == tuple(z.shape) == (64, 16) and out.shape == xb.shape
           and tuple(gen.shape) == (8, 1, 28, 28),
           f"input {tuple(xb.shape)} -> mu {tuple(mu.shape)}, logvar {tuple(logvar.shape)} -> z {tuple(z.shape)} "
           f"-> output {tuple(out.shape)}; prior samples {tuple(gen.shape)}")
    m_ae = ae.ConvAutoencoder(16).to(device)
    record("AE shapes", tuple(m_ae.encode(xb).shape) == (64, 16) and m_ae(xb).shape == xb.shape,
           f"input {tuple(xb.shape)} -> z {tuple(m_ae.encode(xb).shape)} -> output {tuple(m_ae(xb).shape)}")
    record("output ranges", 0 <= float(out.min()) and float(out.max()) <= 1 and 0 <= float(gen.min()) and float(gen.max()) <= 1,
           f"VAE reconstruction [{float(out.min()):.3f}, {float(out.max()):.3f}], samples "
           f"[{float(gen.min()):.3f}, {float(gen.max()):.3f}] (sigmoid)")
    total, bce, kl = vaem.vae_loss(out, xb, mu, logvar)
    total.backward()
    gm, gl = v.fc_mu.weight.grad, v.fc_logvar.weight.grad
    record("gradients through both heads (total loss)",
           all(g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0 for g in (gm, gl)),
           f"|grad| sum: fc_mu {float(gm.abs().sum()):.3e}, fc_logvar {float(gl.abs().sum()):.3e}")
    v.zero_grad()
    mu, logvar = v.encode(xb)
    rec_only = torch.nn.functional.binary_cross_entropy(v.decode(v.reparameterize(mu, logvar)), xb, reduction="sum") / 64
    rec_only.backward()
    g2 = v.fc_logvar.weight.grad
    record("gradient through reparameterization", g2 is not None and float(g2.abs().sum()) > 0,
           f"reconstruction term alone reaches fc_logvar: |grad| sum {float(g2.abs().sum()):.3e}")
    with torch.no_grad():
        mu, logvar = v.encode(xb)
        z1, z2 = v.reparameterize(mu, logvar), v.reparameterize(mu, logvar)
    record("reparameterization samples", float((z1 - z2).abs().max()) > 0, "two draws for the same images differ")

    # determinism
    def short_vae():
        """Train a fresh seed-42 VAE for 30 steps and return its weights (determinism test)."""
        set_determinism(42)
        mm = vaem.ConvVAE(16).to(device)
        opt = torch.optim.Adam(mm.parameters(), lr=1e-3)
        perm = torch.randperm(48000, generator=torch.Generator().manual_seed(42)).to(device)
        for s in range(30):
            x = data["train"][0][perm[s * 128:(s + 1) * 128]]
            x_hat, m_, lv = mm(x)
            t, _, _ = vaem.vae_loss(x_hat, x, m_, lv)
            opt.zero_grad(); t.backward(); opt.step()
        return torch.cat([p.detach().flatten() for p in mm.parameters()])
    d = float((short_vae() - short_vae()).abs().max())
    record("VAE determinism", d == 0.0, f"max weight difference between two seed-42 runs after 30 steps: {d:.2e}")

    # histories
    def num(h, keys):
        """All non-empty values of the given columns of a history, as floats."""
        return [float(r[k]) for r in h for k in keys if r[k] != ""]
    h_ae = list(csv.DictReader(open(AE_RUN / "history.csv")))
    h_v = list(csv.DictReader(open(VAE_RUN / "history.csv")))
    ae_keys = ["train_bce_running", "train_bce", "train_mse", "val_bce", "val_mse"]
    v_keys = [k for k in h_v[0] if k.startswith(("train_", "val_")) and k != "val_active_dims"]
    vals = num(h_ae, ae_keys) + num(h_v, v_keys)
    record("finite losses", all(math.isfinite(x) for x in vals), f"{len(vals)} logged values (AE {len(h_ae)-1} epochs, "
           f"VAE {len(h_v)-1} epochs), all finite")
    for name, h, key, s in (("AE", h_ae, "val_bce", sums["ae"]), ("VAE", h_v, "val_total", sums["vae"])):
        best, gap, max_gap = math.inf, 0, 0
        for r in h[1:]:
            vv = float(r[key])
            gap = 0 if vv < best else gap + 1
            best = min(best, vv)
            max_gap = max(max_gap, gap)
        expected_stop = max_gap >= 10
        record(f"early stopping bookkeeping ({name})", expected_stop == s["stopped_early"] and s["epochs_run"] == len(h) - 1,
               f"{s['epochs_run']} epochs run, longest run without improvement {max_gap} epochs (< 10), "
               f"stopped_early={s['stopped_early']}")

    # checkpoint reloads
    ck = torch.load(AE_RUN / "best.pt", weights_only=False)
    m = ae.ConvAutoencoder(16).to(device); m.load_state_dict(ck["model"])
    b, _ = ae.evaluate(m, xva)
    best_row = min(h_ae[1:], key=lambda r: float(r["val_bce"]))
    record("AE checkpoint reload", ck["epoch"] == int(best_row["epoch"]) and abs(b - float(best_row["val_bce"])) < 1e-3,
           f"best.pt epoch {ck['epoch']}: reloaded val BCE {b:.4f} = history {best_row['val_bce']}")
    ck = torch.load(VAE_RUN / "best.pt", weights_only=False)
    mv = vaem.ConvVAE(16).to(device); mv.load_state_dict(ck["model"])
    e = vaem.evaluate(mv, xva)
    best_row = min(h_v[1:], key=lambda r: float(r["val_total"]))
    record("VAE checkpoint reload", ck["epoch"] == int(best_row["epoch"]) and
           all(abs(e[a] - float(best_row[b_])) < 1e-3 for a, b_ in (("total", "val_total"), ("bce", "val_bce"),
                                                                    ("kl", "val_kl"), ("bce_mean_z", "val_bce_mean_z"))),
           f"best.pt epoch {ck['epoch']}: reloaded val total {e['total']:.4f} (BCE {e['bce']:.4f} + KL {e['kl']:.4f}), "
           f"mean-z BCE {e['bce_mean_z']:.4f} = history")

    # review flags
    flag("near-zero KL / inactive latent dimensions", e["kl"] < KL_FLAG_NATS or e["active_dims"] < ACTIVE_FLAG,
         f"best-checkpoint validation KL {e['kl']:.2f} nats/image; {e['active_dims']} of 16 dimensions with KL > 0.01 nats "
         f"(per-dimension KL {min(e['kl_per_dim']):.2f}-{max(e['kl_per_dim']):.2f}); flag if KL < {KL_FLAG_NATS} or < {ACTIVE_FLAG} active")
    samples = torch.load(VAE_RUN / "samples" / "best.pt").flatten(1)
    real = xva[torch.randperm(len(xva), generator=torch.Generator().manual_seed(0))[:64]].cpu().flatten(1)
    def pairwise(xx):
        """All pairwise L2 distances between the rows of xx (without the zero diagonal)."""
        dd = torch.cdist(xx, xx)
        return dd[~torch.eye(len(xx), dtype=torch.bool)]
    ds, dr = pairwise(samples), pairwise(real)
    ratio = float(ds.mean() / dr.mean())
    near_dup = int((torch.cdist(samples, samples) + torch.eye(64) * 1e9 < 0.1 * dr.median()).sum() // 2)
    flag("repetitive generated samples", ratio < DIVERSITY_FLAG or near_dup > 0,
         f"mean pairwise L2 distance between the 64 best-checkpoint samples {float(ds.mean()):.2f} vs 64 random "
         f"validation images {float(dr.mean()):.2f} (ratio {ratio:.2f}); near-duplicate pairs {near_dup}; "
         f"flag if ratio < {DIVERSITY_FLAG} or any near-duplicate")

    (R / "checks_stage2.json").write_text(json.dumps(res, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED", "| flags for review:", flags or "none")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
