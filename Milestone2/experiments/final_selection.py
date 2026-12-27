"""Write the dated final-selection record (validation results only) BEFORE any test evaluation.

Frozen configurations (seeds 42, 123, 2026; batch 128, Adam 1e-3, at most 80 epochs, patience 10; Milestone 1 split):
    ae16  : matched-comparison AE  - standard ConvAutoencoder, latent 16, BCE
    vae16 : matched-comparison VAE - ConvVAE with the same convolutional widths, latent 16, beta = 1, BCE + KL
    ae64  : higher-reconstruction AE - standard ConvAutoencoder, latent 64, BCE
The beta = 0.5 and beta = 2 VAEs remain KL-weight experiments and are not selected.

The record stores every checkpoint path and its sha256 (plus summary.json / history.csv hashes) and the validation
numbers behind each choice. It refuses to overwrite an existing record. No test data is read here.
-> results/final/selection_record.json and selection_record.md

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/final_selection.py
"""
import datetime
import json
import statistics as st
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from common import M2_DIR, SPLIT_SHA256, sha256  # noqa: E402

R = M2_DIR / "results"
OUT = R / "final"
SEEDS = (42, 123, 2026)
DIRS = {
    "ae16": {42: "results/ae_latent16_seed42_es80", 123: "results/b1/ae_conv_bce_latent16_seed123_es80",
             2026: "results/b1/ae_conv_bce_latent16_seed2026_es80"},
    "vae16": {s: f"results/vae_latent16_seed{s}_es80" for s in SEEDS},
    "ae64": {s: f"results/ae_latent64_seed{s}_es80" for s in SEEDS},
}


def main():
    """Freeze the final configurations and checkpoints from validation results only (refuses to overwrite)."""
    OUT.mkdir(parents=True, exist_ok=True)
    rec_path = OUT / "selection_record.json"
    if rec_path.exists():
        sys.exit(f"{rec_path} already exists; the selection is frozen and will not be rewritten.")

    # Read the validation results of the latent-size and KL-weight studies (no test data)
    lat = json.loads((R / "latent_study" / "three_seeds" / "latent_results_3seeds.json").read_text())
    beta = json.loads((R / "b2" / "beta_study" / "beta_results.json").read_text())
    v = lambda L, mod, key: [r[key] for r in lat["runs"] if r["latent_dim"] == L and r["model"] == mod]
    ms = lambda x, d: f"{st.mean(x):.{d}f} ± {st.stdev(x):.{d}f}"
    vae64_vs_16 = [b < a for a, b in zip(v(16, "VAE", "val_recon_bce"), v(64, "VAE", "val_recon_bce"))]

    # The validation evidence that the choice is based on
    evidence = {
        "ae_latent_runs_val_recon_bce": {L: ms(v(L, "AE", "val_recon_bce"), 2) for L in (2, 16, 64)},
        "vae_latent_runs_val_recon_bce_mean_z": {L: ms(v(L, "VAE", "val_recon_bce"), 2) for L in (2, 16, 64)},
        "vae_latent_runs_val_mse": {L: ms(v(L, "VAE", "val_mse_per_pixel"), 5) for L in (2, 16, 64)},
        "vae_active_dims_per_seed": {L: v(L, "VAE", "active_dims") for L in (2, 16, 64)},
        "vae64_better_than_vae16_recon_bce_per_seed": dict(zip(map(str, SEEDS), vae64_vs_16)),
    }
    # The three frozen configurations and the reason for each one
    configs = {
        "ae16": {"role": "matched-comparison AE",
                 "model": "ConvAutoencoder (Conv 32/64 stride 2 -> Linear 3136->16; mirrored decoder, sigmoid)",
                 "latent_dim": 16, "loss": "BCE summed over 784 pixels, mean over images",
                 "reason": "Standard convolutional AE at the same latent size and widths as the VAE, so the AE/VAE "
                           "comparison differs only in the probabilistic encoder and the KL term."},
        "vae16": {"role": "matched-comparison VAE",
                  "model": "ConvVAE (same conv widths; separate mu / logvar heads 3136->16; same decoder)",
                  "latent_dim": 16, "beta": 1.0, "loss": "BCE + 1.0 * KL (negative ELBO)",
                  "reason": "Latent 16 rather than 64: latent 64 gave no consistent validation reconstruction gain across "
                            f"seeds (recon BCE from mu {evidence['vae_latent_runs_val_recon_bce_mean_z'][16]} at 16 vs "
                            f"{evidence['vae_latent_runs_val_recon_bce_mean_z'][64]} at 64; lower at 64 in "
                            f"{sum(vae64_vs_16)}/3 seeds) and used only {v(64, 'VAE', 'active_dims')} of 64 dimensions. "
                            "beta = 1 is the standard VAE; beta 0.5 and 2 remain KL-weight experiments."},
        "ae64": {"role": "higher-reconstruction AE",
                 "model": "ConvAutoencoder, latent 64", "latent_dim": 64, "loss": "BCE summed over 784 pixels, mean over images",
                 "reason": "Lowest validation reconstruction BCE among the AE latent-size runs "
                           f"({evidence['ae_latent_runs_val_recon_bce'][64]} at 64 vs {evidence['ae_latent_runs_val_recon_bce'][16]} "
                           f"at 16 and {evidence['ae_latent_runs_val_recon_bce'][2]} at 2). Reported separately from the "
                           "matched latent-16 comparison."},
    }
    for key, cfg in configs.items():
        # Record each seed's checkpoint with its SHA-256, so it cannot be swapped later
        cfg["checkpoints"] = {}
        for s in SEEDS:
            d = M2_DIR / DIRS[key][s]
            summ = json.loads((d / "summary.json").read_text())
            cfg["checkpoints"][str(s)] = {
                "directory": DIRS[key][s], "checkpoint": f"{DIRS[key][s]}/best.pt",
                "best_pt_sha256": sha256(d / "best.pt"), "summary_sha256": sha256(d / "summary.json"),
                "history_sha256": sha256(d / "history.csv"),
                "best_epoch": summ["best_epoch"], "epochs_run": summ["epochs_run"], "stopped_early": summ["stopped_early"],
                "validation_at_best": summ.get("best_val") or {"val_bce": summ["best_val_bce"], "val_mse": summ["best_val_mse_per_pixel"]},
            }
    # The selection record: written once, never rewritten
    record = {
        "date": datetime.date.today().isoformat(),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "basis": "validation results only (12,000-image validation split); no test image has been evaluated by any model",
        "split_sha256": SPLIT_SHA256,
        "seeds": list(SEEDS),
        "training_settings": "Adam lr 0.001, batch 128, at most 80 epochs, patience 10; checkpoint = lowest validation "
                             "value of each run's own objective",
        "configurations": configs,
        "not_selected": {"vae_beta0.5": "KL-weight experiment", "vae_beta2": "KL-weight experiment",
                         "vae_latent2/64, ae_latent2": "latent-size study runs",
                         "mlp / deepconv AEs, MSE / L1 AEs": "Part B.1 study runs"},
        "validation_evidence": evidence,
        "beta_study_validation_note": "beta runs: " + "; ".join(f"beta {r['beta']:g}: recon BCE (mu) {r['val_bce_mean_z']}, KL {r['val_kl']}"
                                                         for r in beta["summary"]),
        "test_protocol": "Each frozen checkpoint is evaluated exactly once on the 10,000-image test set with test_eval.py; "
                         "no training or change of selection afterwards.",
    }
    rec_path.write_text(json.dumps(record, indent=2))
    # Readable Markdown copy of the record
    md = [f"# Final selection record ({record['date']})", "", f"Basis: {record['basis']}.", "",
          f"Split sha256: `{SPLIT_SHA256}`. Seeds: 42, 123, 2026. {record['training_settings']}.", ""]
    for key, cfg in configs.items():
        md += [f"## {cfg['role']} (`{key}`)", "", f"- Model: {cfg['model']}", f"- Loss: {cfg['loss']}",
               f"- Reason: {cfg['reason']}", "", "| Seed | Checkpoint | sha256 (best.pt) | Best epoch | Epochs run |", "|---|---|---|---|---|"]
        for s, c in cfg["checkpoints"].items():
            md.append(f"| {s} | `{c['checkpoint']}` | `{c['best_pt_sha256']}` | {c['best_epoch']} | {c['epochs_run']} |")
        md.append("")
    md += ["Not selected: β = 0.5 and β = 2 VAEs (KL-weight experiments) and all other study runs.", "",
           record["test_protocol"]]
    (OUT / "selection_record.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nselection_record.json sha256: {sha256(rec_path)}")


if __name__ == "__main__":
    main()
