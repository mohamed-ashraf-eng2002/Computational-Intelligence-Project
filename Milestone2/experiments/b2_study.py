"""Part B.2 analysis: KL-weight (beta) study and the three-seed latent-size table.

1. beta study, latent 16, seeds 42 / 123 / 2026: beta = 1 (the standard VAE) and the KL-weight experiments
   beta = 0.5 and beta = 2. Same split, BCE reconstruction term, Adam 1e-3, batch 128, at most 80 epochs, patience 10.
   Each run's checkpoint is chosen by its own validation objective BCE + beta * KL; those objectives differ
   between beta values and are never compared with each other. The shared measures are:
       reconstruction BCE from sampled z (fixed evaluation noise) and from z = mu, per-pixel MSE (z = mu),
       unweighted KL, active dimensions (KL > 0.01 nats).
   beta * KL and the run's own objective are reported for completeness only.
   Collapse check only (not a sample-quality measure): pixel-space mean pairwise L2 distance of the 64 fixed prior
   samples relative to 64 random validation images, and near-duplicate pairs (distance < 0.1 x the median real distance).
   -> results/b2/beta_study/

2. latent-size table over seeds 42 / 123 / 2026 for AE and VAE (beta = 1) at latent sizes 2, 16 and 64, mean ± std.
   -> results/latent_study/three_seeds/   (the seed-42 table and 2-D plots in results/latent_study/ are kept as they are)

The test set is not used. Usage (from the repository root):  .venv/bin/python Milestone2/experiments/b2_study.py
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from common import CLASSES, M2_DIR, check_split, get_device, load_data  # noqa: E402

R = M2_DIR / "results"
SEEDS = (42, 123, 2026)
BETAS = (0.5, 1.0, 2.0)
DIMS = (2, 16, 64)
INDEX_FILE = R / "ae_latent16_seed42" / "reconstruction_indices.json"
OUT_B = R / "b2" / "beta_study"
OUT_L = R / "latent_study" / "three_seeds"
COL = {0.5: "#DD8452", 1.0: "#4C72B0", 2.0: "#55A868", "AE": "#4C72B0", "VAE": "#C44E52"}


def beta_label(b):
    """Label used in tables and figures for a KL weight beta."""
    return "β = 1 (standard VAE)" if b == 1 else f"β = {b:g} (KL-weight experiment)"


def vae_dir(L, seed, beta=1.0):
    """Result folder of a VAE run (beta = 1 runs live in results/, the others in results/b2/)."""
    if beta == 1:
        return R / f"vae_latent{L}_seed{seed}_es80"
    return R / "b2" / f"vae_latent{L}_beta{beta:g}_seed{seed}_es80"


def ae_dir(L, seed):
    """Result folder of the matching conv AE run for latent size L and a seed."""
    if L == 16 and seed == 42:
        return R / "ae_latent16_seed42_es80"
    if L == 16:
        return R / "b1" / f"ae_conv_bce_latent16_seed{seed}_es80"     # reproduced exactly by autoencoder.py
    return R / f"ae_latent{L}_seed{seed}_es80"


def load_vae(d, L, device):
    """Load a VAE run: model at its best checkpoint, checkpoint, summary and history rows."""
    ck = torch.load(d / "best.pt", weights_only=False)
    m = vaem.ConvVAE(L).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, ck, json.loads((d / "summary.json").read_text()), list(csv.DictReader(open(d / "history.csv")))


def load_ae(d, L, device):
    """Load an AE run: model at its best checkpoint, checkpoint and summary."""
    ck = torch.load(d / "best.pt", weights_only=False)
    m = ae.ConvAutoencoder(L).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, ck, json.loads((d / "summary.json").read_text())


def fixed_draws(L):
    """The same 64 prior draws z ~ N(0, I) (seed SAMPLE_SEED), so samples are comparable across runs."""
    return torch.randn(64, L, generator=torch.Generator().manual_seed(vaem.SAMPLE_SEED))


def collapse_check(samples, real):
    """Detect sample collapse: mean pairwise distance of samples / of real images, and near-duplicate pairs."""
    s = samples.flatten(1).cpu()
    ds = torch.cdist(s, s)[~torch.eye(64, dtype=torch.bool)]
    dr = torch.cdist(real, real)[~torch.eye(len(real), dtype=torch.bool)]
    nd = int(((torch.cdist(s, s) + torch.eye(64) * 1e9) < 0.1 * dr.median()).sum() // 2)
    return round(float(ds.mean() / dr.mean()), 3), nd


def ms(v, d):
    """Format values as 'mean ± sample std' over the seeds."""
    return f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"


def consistent(runs, key, a, b, field):
    """True if run group a < group b in every seed (paired by seed)."""
    return all(next(r for r in runs if r[field] == a and r["seed"] == s)[key] <
               next(r for r in runs if r[field] == b and r["seed"] == s)[key] for s in SEEDS)


def main():
    """Part B.2: KL-weight study (beta = 0.5, 1, 2) and the three-seed AE vs VAE latent-size table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bar(path, groups, values, colors, ylabel, title):
        """Bar chart of the seed mean with an error bar (std) and the individual seeds as dots."""
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for i, (g, v) in enumerate(zip(groups, values)):
            ax.bar(i, st.mean(v), yerr=st.stdev(v), color=colors[i], alpha=0.85, capsize=6)
            ax.scatter([i] * len(v), v, color="black", s=12, zorder=3)
        ax.set_xticks(range(len(groups)), groups)
        lo, hi = min(min(v) for v in values), max(max(v) for v in values)
        pad = 0.25 * (hi - lo) if hi > lo else 0.1 * abs(hi) + 1
        ax.set_ylim(max(0, lo - pad), hi + pad)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

    device = get_device()
    data = load_data(device)
    check_split(data)
    xva = data["val"][0]
    idx = json.loads(INDEX_FILE.read_text())["val_positions"]
    real = xva[torch.randperm(len(xva), generator=torch.Generator().manual_seed(0))[:64].to(xva.device)].flatten(1).cpu()

    # ---------------------------------------------------------------- 1. beta study
    OUT_B.mkdir(parents=True, exist_ok=True)
    runs, curves, m42 = [], {}, {}
    for beta in BETAS:
        for seed in SEEDS:
            d = vae_dir(16, seed, beta)
            m, ck, s, hist = load_vae(d, 16, device)
            ev = vaem.evaluate(m, xva, beta=beta)
            with torch.no_grad():
                samples = m.sample(fixed_draws(16).to(device))
            ratio, nd = collapse_check(samples, real)
            runs.append(dict(beta=beta, seed=seed, directory=str(d.relative_to(M2_DIR)), best_epoch=ck["epoch"],
                             epochs_run=s["epochs_run"], reached_epoch_cap=s["epochs_run"] == 80 and not s["stopped_early"],
                             time_per_epoch_s=s["mean_epoch_time_s"],
                             val_bce_sampled_z=round(ev["bce"], 4), val_bce_mean_z=round(ev["bce_mean_z"], 4),
                             val_mse_mean_z=round(ev["mse_mean_z"], 6), val_kl=round(ev["kl"], 4),
                             val_beta_kl=round(beta * ev["kl"], 4), val_own_objective=round(ev["total"], 4),
                             active_dims=ev["active_dims"], sample_spread_ratio=ratio, near_duplicate_pairs=nd))
            curves[(beta, seed)] = {k: [float(h[k]) for h in hist[1:]] for k in ("val_kl", "val_bce_mean_z", "val_bce")}
            if seed == 42:
                m42[beta] = (m, ck, samples)

    with open(OUT_B / "beta_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys())); w.writeheader(); w.writerows(runs)
    g = lambda b: [r for r in runs if r["beta"] == b]
    md = ["| KL weight | Best epoch | Epochs trained | Recon BCE, z = μ | Recon BCE, sampled z | MSE/pixel (z = μ) | KL (unweighted) | β × KL | Own objective BCE + β·KL | Active dims | Sample spread ratio (collapse check) | Near-dup pairs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = []
    for b in BETAS:
        r = g(b)
        row = dict(beta=b, label=beta_label(b), best_epoch=ms([x["best_epoch"] for x in r], 1),
                   epochs_trained=ms([x["epochs_run"] for x in r], 1), cap_reached=f"{sum(x['reached_epoch_cap'] for x in r)}/3",
                   val_bce_mean_z=ms([x["val_bce_mean_z"] for x in r], 2), val_bce_sampled_z=ms([x["val_bce_sampled_z"] for x in r], 2),
                   val_mse_mean_z=ms([x["val_mse_mean_z"] for x in r], 5), val_kl=ms([x["val_kl"] for x in r], 2),
                   val_beta_kl=ms([x["val_beta_kl"] for x in r], 2), val_own_objective=ms([x["val_own_objective"] for x in r], 2),
                   active_dims=ms([x["active_dims"] for x in r], 1), sample_spread_ratio=ms([x["sample_spread_ratio"] for x in r], 3),
                   near_duplicate_pairs=[x["near_duplicate_pairs"] for x in r])
        summary.append(row)
        md.append(f"| {row['label']} | {row['best_epoch']} | {row['epochs_trained']} (cap {row['cap_reached']}) | {row['val_bce_mean_z']} | "
                  f"{row['val_bce_sampled_z']} | {row['val_mse_mean_z']} | {row['val_kl']} | {row['val_beta_kl']} | "
                  f"{row['val_own_objective']} *(not comparable across β)* | {row['active_dims']} | {row['sample_spread_ratio']} | "
                  f"{'/'.join(map(str, row['near_duplicate_pairs']))} |")
    md.append("\nMean ± sample std over seeds 42, 123, 2026 (validation set, each run's best checkpoint by its own "
              "BCE + β·KL). The own-objective column uses a different β in each row and is not a shared metric. "
              "Spread ratio = mean pairwise pixel distance of 64 fixed prior samples / that of 64 random validation "
              "images; a collapse check only, not a measure of sample quality.")
    order = {}
    for key in ("val_bce_mean_z", "val_bce_sampled_z", "val_mse_mean_z", "val_kl", "active_dims", "sample_spread_ratio"):
        order[key] = {"0.5 < 1 in all seeds": consistent(runs, key, 0.5, 1.0, "beta"),
                      "1 < 2 in all seeds": consistent(runs, key, 1.0, 2.0, "beta"),
                      "1 < 0.5 in all seeds": consistent(runs, key, 1.0, 0.5, "beta"),
                      "2 < 1 in all seeds": consistent(runs, key, 2.0, 1.0, "beta")}
    md.append("\nSeed-by-seed orderings (paired by seed):\n")
    for k, v in order.items():
        md.append(f"- {k}: " + "; ".join(f"{a}: {b}" for a, b in v.items()))
    (OUT_B / "beta_table.md").write_text("\n".join(md) + "\n")
    (OUT_B / "beta_results.json").write_text(json.dumps({"runs": runs, "summary": summary, "seedwise_orderings": order}, indent=2))
    print("\n".join(md))

    labels = [f"β = {b:g}" + (" (standard)" if b == 1 else "") for b in BETAS]
    cols = [COL[b] for b in BETAS]
    for key, ylabel in (("val_bce_mean_z", "Reconstruction BCE, z = μ (nats/image)"),
                        ("val_bce_sampled_z", "Reconstruction BCE, sampled z (nats/image)"),
                        ("val_mse_mean_z", "MSE per pixel, z = μ"), ("val_kl", "Unweighted KL (nats/image)"),
                        ("active_dims", "Active latent dimensions (KL > 0.01)"),
                        ("sample_spread_ratio", "Sample spread / real spread (collapse check)")):
        bar(OUT_B / f"beta_{key}.png", labels, [[x[key] for x in g(b)] for b in BETAS], cols, ylabel,
            f"VAE latent 16, KL weight β: {ylabel.split(' (')[0].lower()}\n(validation, best checkpoints; bar = mean,\n"
            "error bar = std, dots = seeds 42/123/2026)")
    for key, ylabel in (("val_kl", "Validation KL, unweighted (nats/image)"),
                        ("val_bce_mean_z", "Validation reconstruction BCE, z = μ (nats/image)")):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for b in BETAS:
            cs = [curves[(b, s)][key] for s in SEEDS]
            n = min(len(c) for c in cs)
            mean = [st.mean(c[e] for c in cs) for e in range(n)]
            sd = [st.stdev(c[e] for c in cs) for e in range(n)]
            ep = list(range(1, n + 1))
            ax.plot(ep, mean, color=COL[b], label=beta_label(b))
            ax.fill_between(ep, [a - c for a, c in zip(mean, sd)], [a + c for a, c in zip(mean, sd)], color=COL[b], alpha=0.2)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(f"VAE latent 16: {ylabel.lower()} per epoch\n(mean ± std over 3 seeds; 80-epoch cap)", fontsize=10)
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(OUT_B / f"beta_curve_{key}.png", dpi=200); plt.close(fig)

    x = xva[idx]
    for b in BETAS:
        m, ck, samples = m42[b]
        with torch.no_grad():
            r = m.decode(m.encode(x)[0])
        fig, axes = plt.subplots(4, 10, figsize=(12, 5.6))
        for k in range(20):
            col, pair = k // 2, k % 2
            for j, img in enumerate((x[k], r[k])):
                a = axes[2 * pair + j, col]
                a.imshow(img.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([])
                if 2 * pair + j == 0:
                    a.set_title(CLASSES[col], fontsize=9)
        for r_ in range(4):
            axes[r_, 0].set_ylabel(["Original", "VAE (z = μ)"][r_ % 2], fontsize=9)
        fig.suptitle(f"VAE latent 16, {beta_label(b)}: the 20 fixed validation images and reconstructions from z = μ "
                     f"(seed 42, best epoch {ck['epoch']})", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT_B / f"beta{b:g}_reconstructions.png", dpi=200); plt.close(fig)
        torch.save(samples.cpu(), OUT_B / f"beta{b:g}_samples.pt")
        vaem.save_grid(samples, OUT_B / f"beta{b:g}_samples.png",
                       f"VAE latent 16, {beta_label(b)}\n64 samples from fixed draws z ~ N(0, I) "
                       f"(seed {vaem.SAMPLE_SEED})\nseed-42 model, best epoch {ck['epoch']}")

    # ---------------------------------------------------------------- 2. latent-size table over three seeds
    OUT_L.mkdir(parents=True, exist_ok=True)
    lr_ = []
    for L in DIMS:
        for seed in SEEDS:
            ad, vd = ae_dir(L, seed), vae_dir(L, seed)
            ma, cka, sa = load_ae(ad, L, device)
            b_, m_ = ae.evaluate(ma, xva)
            lr_.append(dict(latent_dim=L, model="AE", seed=seed, directory=str(ad.relative_to(M2_DIR)), best_epoch=cka["epoch"],
                            epochs_run=sa["epochs_run"], reached_epoch_cap=sa["epochs_run"] == 80 and not sa["stopped_early"],
                            val_recon_bce=round(b_, 4), val_mse_per_pixel=round(m_, 6), val_bce_sampled_z="", val_kl="",
                            val_total="", active_dims="", sample_spread_ratio="", near_duplicate_pairs=""))
            mv, ckv, sv, _ = load_vae(vd, L, device)
            ev = vaem.evaluate(mv, xva)
            with torch.no_grad():
                ratio, nd = collapse_check(mv.sample(fixed_draws(L).to(device)), real)
            lr_.append(dict(latent_dim=L, model="VAE", seed=seed, directory=str(vd.relative_to(M2_DIR)), best_epoch=ckv["epoch"],
                            epochs_run=sv["epochs_run"], reached_epoch_cap=sv["epochs_run"] == 80 and not sv["stopped_early"],
                            val_recon_bce=round(ev["bce_mean_z"], 4), val_mse_per_pixel=round(ev["mse_mean_z"], 6),
                            val_bce_sampled_z=round(ev["bce"], 4), val_kl=round(ev["kl"], 4), val_total=round(ev["total"], 4),
                            active_dims=ev["active_dims"], sample_spread_ratio=ratio, near_duplicate_pairs=nd))
    with open(OUT_L / "latent_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lr_[0].keys())); w.writeheader(); w.writerows(lr_)
    gl = lambda L, mod: [r for r in lr_ if r["latent_dim"] == L and r["model"] == mod]
    md = ["| Latent | Model | Best epoch | Epochs trained | Recon BCE (VAE: z = μ) | MSE/pixel | VAE: BCE sampled z | VAE: KL | VAE: total BCE + KL | Active dims | Spread ratio (collapse check) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    lsum = []
    for L in DIMS:
        for mod in ("AE", "VAE"):
            r = gl(L, mod)
            row = dict(latent_dim=L, model=mod, best_epoch=ms([x["best_epoch"] for x in r], 1),
                       epochs_trained=ms([x["epochs_run"] for x in r], 1), cap_reached=f"{sum(x['reached_epoch_cap'] for x in r)}/3",
                       val_recon_bce=ms([x["val_recon_bce"] for x in r], 2), val_mse_per_pixel=ms([x["val_mse_per_pixel"] for x in r], 5))
            if mod == "VAE":
                row.update(val_bce_sampled_z=ms([x["val_bce_sampled_z"] for x in r], 2), val_kl=ms([x["val_kl"] for x in r], 2),
                           val_total=ms([x["val_total"] for x in r], 2), active_dims=ms([x["active_dims"] for x in r], 1),
                           active_dims_per_seed=[x["active_dims"] for x in r],
                           sample_spread_ratio=ms([x["sample_spread_ratio"] for x in r], 3))
            lsum.append(row)
            md.append(f"| {L} | {mod} | {row['best_epoch']} | {row['epochs_trained']} (cap {row['cap_reached']}) | {row['val_recon_bce']} | "
                      f"{row['val_mse_per_pixel']} | {row.get('val_bce_sampled_z', '–')} | {row.get('val_kl', '–')} | "
                      f"{row.get('val_total', '–')} | {row.get('active_dims', '–')}"
                      f"{' (' + '/'.join(map(str, row['active_dims_per_seed'])) + ')' if mod == 'VAE' else ''} | "
                      f"{row.get('sample_spread_ratio', '–')} |")
    md.append("\nMean ± sample std over seeds 42, 123, 2026 (validation set; each model's best checkpoint by its own "
              "objective). Recon BCE and MSE are the shared measures; the VAE total includes KL and is not ranked against "
              "the AE's BCE. Active dims per seed in brackets (42/123/2026).")
    lord = {}
    for L in DIMS:
        for key in ("val_recon_bce", "val_mse_per_pixel"):
            ae_r, va_r = gl(L, "AE"), gl(L, "VAE")
            lord[f"latent {L}, {key}"] = {
                "AE < VAE in all seeds": all(a[key] < v[key] for a, v in zip(ae_r, va_r)),
                "VAE < AE in all seeds": all(v[key] < a[key] for a, v in zip(ae_r, va_r))}
    for mod in ("AE", "VAE"):
        for key in ("val_recon_bce", "val_mse_per_pixel"):
            for L1, L2 in ((2, 16), (16, 64)):
                lord[f"{mod}, {key}: latent {L2} < latent {L1} in all seeds"] = all(
                    b[key] < a[key] for a, b in zip(gl(L1, mod), gl(L2, mod)))
    md.append("\nSeed-by-seed orderings (paired by seed):\n")
    md += [f"- {k}: {v}" for k, v in lord.items()]
    (OUT_L / "latent_table_3seeds.md").write_text("\n".join(md) + "\n")
    (OUT_L / "latent_results_3seeds.json").write_text(json.dumps({"runs": lr_, "summary": lsum, "seedwise_orderings": lord}, indent=2))
    with open(OUT_L / "latent_table_3seeds.csv", "w", newline="") as f:
        keys = sorted({k for r in lsum for k in r}, key=lambda k: list(lsum[1].keys()).index(k) if k in lsum[1] else 99)
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(lsum)
    print("\n".join(md))

    for key, ylabel in (("val_recon_bce", "Validation reconstruction BCE (nats/image; VAE: z = μ)"),
                        ("val_mse_per_pixel", "Validation MSE per pixel (VAE: z = μ)")):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for mod in ("AE", "VAE"):
            mean = [st.mean(x[key] for x in gl(L, mod)) for L in DIMS]
            sd = [st.stdev(x[key] for x in gl(L, mod)) for L in DIMS]
            ax.errorbar(range(3), mean, yerr=sd, marker="o", capsize=5, color=COL[mod], label=mod if mod == "AE" else "VAE (β = 1)")
            for i, L in enumerate(DIMS):
                ax.scatter([i] * 3, [x[key] for x in gl(L, mod)], color=COL[mod], s=10, alpha=0.6)
        ax.set_xticks(range(3), [str(L) for L in DIMS]); ax.set_xlabel("Latent size")
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.legend()
        ax.set_title(f"{ylabel.split(' (')[0]} vs latent size\n(mean ± std over seeds 42/123/2026, dots = seeds)", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT_L / f"latent_{key}.png", dpi=200); plt.close(fig)
    for key, ylabel in (("val_kl", "VAE validation KL (nats/image)"), ("active_dims", "VAE active latent dimensions (KL > 0.01)")):
        bar(OUT_L / f"latent_vae_{key}.png", [f"latent {L}" for L in DIMS], [[x[key] for x in gl(L, "VAE")] for L in DIMS],
            ["#C44E52"] * 3, ylabel, f"{ylabel} by latent size\n(bar = mean, error bar = std, dots = seeds 42/123/2026)")


if __name__ == "__main__":
    main()
