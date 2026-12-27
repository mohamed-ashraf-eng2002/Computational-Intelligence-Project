"""Generated samples from the conventional AE and the standard VAE (latent 16, seed 42), without retraining.

Both models are the frozen checkpoints of results/final/selection_record.json (sha256 checked before loading).

Conventional AE: it has no prior over codes, so after training we
  1. encode the 48,000 training images only (no validation or test image is used),
  2. fit a full-covariance Gaussian N(m, C) to the 16-D codes (float64; m = mean, C = unbiased sample covariance),
  3. draw z = m + L eps with C = L L^T (Cholesky) and decode with the AE decoder.
  Regularization rule, fixed in advance: if the Cholesky factorization of C fails, add
  1e-6 * (trace(C) / 16) * I and retry; the amount used (0 when not needed) is saved. It is never chosen by looking at
  the samples.
Standard VAE: decode z = eps, i.e. draws from its training prior N(0, I).

eps is the same 64 x 16 standard normal draw for both models: torch.randn(64, 16) from a CPU generator with seed 2026
(vae.SAMPLE_SEED), which is also the fixed draw used for the existing VAE sample grids.
Everything runs on the CPU with deterministic algorithms so the saved files regenerate identically.

Outputs (results/sampling_ae_vae/): fit.pt (m, C, L, regularization), codes.pt (eps, AE codes, VAE codes),
samples.pt (decoded images), ae_samples.png, vae_samples.png, sampling_record.json,
run_info.json (time written and sha256 of each output file).
The script refuses to overwrite existing outputs; checks_sampling.py regenerates them in a temporary folder and compares.

Usage (from the repository root):  .venv/bin/python Milestone2/experiments/ae_vae_sampling.py
"""
import datetime
import hashlib
import io
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import vae as vaem  # noqa: E402
from common import M2_DIR, load_split, sha256  # noqa: E402

OUT = M2_DIR / "results" / "sampling_ae_vae"
RECORD = M2_DIR / "results" / "final" / "selection_record.json"
SEED, LATENT, N_SAMPLES = 42, 16, 64
JITTER_REL = 1e-6                       # used only if the Cholesky factorization fails


def load_frozen(key):
    """Load a frozen latent-16 checkpoint (seed 42) after checking its SHA-256."""
    c = json.loads(RECORD.read_text())["configurations"][key]["checkpoints"][str(SEED)]
    raw = (M2_DIR / c["checkpoint"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != c["best_pt_sha256"]:
        raise RuntimeError(f"{c['checkpoint']} differs from the frozen record")
    m = (vaem.ConvVAE if key == "vae16" else ae.ConvAutoencoder)(LATENT)
    m.load_state_dict(torch.load(io.BytesIO(raw), weights_only=False)["model"])
    return m.eval(), c


def training_images():
    """The 48,000 training images of the fixed split, in [0, 1]; validation and test images are not loaded."""
    from torchvision import datasets
    from common import DATA_DIR
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    tr_idx, va_idx = load_split()
    assert len(tr_idx) == 48000 and not set(tr_idx.tolist()) & set(va_idx.tolist())
    return train.data[tr_idx].float().div(255).unsqueeze(1), tr_idx


@torch.no_grad()
def generate(out):
    """Fit a Gaussian to the AE's training codes, then decode the same 64 draws with the AE and the VAE."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    ae_model, ae_ck = load_frozen("ae16")
    vae_model, vae_ck = load_frozen("vae16")

    x_tr, tr_idx = training_images()
    codes = torch.cat([ae_model.encode(x_tr[i:i + 2000]) for i in range(0, len(x_tr), 2000)]).double()
    m = codes.mean(0)
    C = torch.cov(codes.T)                                   # unbiased, 16 x 16
    jitter = 0.0
    L, info = torch.linalg.cholesky_ex(C)
    if info.item() != 0:
        jitter = JITTER_REL * C.trace().item() / LATENT
        L = torch.linalg.cholesky(C + jitter * torch.eye(LATENT, dtype=C.dtype))

    eps = torch.randn(N_SAMPLES, LATENT, generator=torch.Generator().manual_seed(vaem.SAMPLE_SEED))
    z_ae = (m + eps.double() @ L.T).float()
    z_vae = eps.clone()
    x_ae, x_vae = ae_model.decode(z_ae), vae_model.sample(z_vae)

    torch.save({"mean": m, "cov": C, "chol": L, "jitter_added": jitter, "n_codes": len(codes)}, out / "fit.pt")
    torch.save({"eps": eps, "z_ae": z_ae, "z_vae": z_vae}, out / "codes.pt")
    torch.save({"ae": x_ae, "vae": x_vae}, out / "samples.pt")
    vaem.save_grid(x_ae, out / "ae_samples.png",
                   "Conventional AE (latent 16, seed 42): 64 codes from a Gaussian\nfitted to its training codes after training")
    vaem.save_grid(x_vae, out / "vae_samples.png",
                   "Standard VAE (latent 16, β = 1, seed 42): 64 codes from\nits training prior N(0, I)")

    ev = torch.linalg.eigvalsh(C)
    rec = {
        "ae_checkpoint": ae_ck["checkpoint"], "ae_sha256": ae_ck["best_pt_sha256"],
        "vae_checkpoint": vae_ck["checkpoint"], "vae_sha256": vae_ck["best_pt_sha256"],
        "fit_images": "training split only", "n_codes": len(codes),
        "train_idx_sha256": hashlib.sha256(tr_idx.numpy().tobytes()).hexdigest(),
        "fit": "full-covariance Gaussian, float64, unbiased covariance (torch.cov)",
        "regularization_rule": f"add {JITTER_REL} * trace(C)/{LATENT} * I only if Cholesky fails",
        "jitter_added": jitter,
        "cov_eigenvalues_min_max": [ev.min().item(), ev.max().item()],
        "cov_condition_number": (ev.max() / ev.min()).item(),
        "code_mean_norm": m.norm().item(), "code_std_per_dim": C.diag().sqrt().tolist(),
        "sample_seed": vaem.SAMPLE_SEED, "n_samples": N_SAMPLES,
        "eps": "torch.randn(64, 16, generator=torch.Generator().manual_seed(2026)), shared by both models",
        "ae_codes": "z = mean + eps @ chol.T", "vae_codes": "z = eps (prior N(0, I))",
        "device": "cpu, torch.use_deterministic_algorithms(True), 1 thread", "torch": torch.__version__,
    }
    (out / "sampling_record.json").write_text(json.dumps(rec, indent=2))
    return rec


def main():
    """Generate the AE and VAE samples once and record the hash of every output file."""
    if (OUT / "sampling_record.json").exists():
        sys.exit(f"{OUT} already exists; refusing to overwrite (run checks_sampling.py to regenerate and compare).")
    rec = generate(OUT)
    hashes = {p.name: sha256(p) for p in sorted(OUT.iterdir())}
    (OUT / "run_info.json").write_text(json.dumps(
        {"written_at": datetime.datetime.now().isoformat(timespec="seconds"), "file_sha256": hashes}, indent=2))
    print(json.dumps({k: rec[k] for k in ("n_codes", "jitter_added", "cov_condition_number", "code_mean_norm")}, indent=2))


if __name__ == "__main__":
    main()
