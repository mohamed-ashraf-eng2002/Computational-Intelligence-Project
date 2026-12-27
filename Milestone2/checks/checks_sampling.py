"""Checks for ae_vae_sampling.py -> results/sampling_ae_vae/checks_sampling.json

1. both checkpoints match the frozen selection record (sha256);
2. the Gaussian was fitted to the 48,000 training codes only (training indices of the fixed split, disjoint from
   validation; the sampling script never loads the test set) and an independent float64 NumPy re-fit gives the same
   mean and covariance; Cholesky succeeded without regularization exactly when jitter_added = 0;
3. eps is the fixed seed-2026 draw, AE codes = m + eps L^T, VAE codes = eps; all codes and pixels finite, pixels in [0, 1];
4. regenerating everything in a temporary folder gives byte-identical files;
5. the VAE samples agree with the existing seed-42 VAE sample tensor (samples/best.pt, decoded on the GPU after
   training) up to float noise;
6. the test results and all earlier result files are unchanged (manifests/*.sha256; a missing manifest fails).
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import ae_vae_sampling as S  # noqa: E402
import checks_manifests as M  # noqa: E402
import vae as vaem  # noqa: E402
from common import M2_DIR, load_split  # noqa: E402

OUT = S.OUT
res = []


def check(name, ok, detail=""):
    """Store one check result (pass/fail with a detail text) and print it."""
    res.append({"check": name, "passed": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def h(p):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    """Check the AE/VAE sampling stage: training-only fit, independent re-fit, regeneration, earlier results."""
    rec = json.loads((OUT / "sampling_record.json").read_text())
    fit, codes, smp = (torch.load(OUT / f, weights_only=False) for f in ("fit.pt", "codes.pt", "samples.pt"))

    # 1
    sel = json.loads(S.RECORD.read_text())["configurations"]
    for key, ck in (("ae16", rec["ae_checkpoint"]), ("vae16", rec["vae_checkpoint"])):
        want = sel[key]["checkpoints"]["42"]["best_pt_sha256"]
        check(f"{key} seed-42 checkpoint matches frozen hash", h(M2_DIR / ck) == want, want[:16])

    # 2
    tr_idx, va_idx = load_split()
    check("fit used the 48,000 training-split images", fit["n_codes"] == 48000 == len(tr_idx)
          and rec["train_idx_sha256"] == hashlib.sha256(tr_idx.numpy().tobytes()).hexdigest())
    check("training and validation indices disjoint", not set(tr_idx.tolist()) & set(va_idx.tolist()))
    src = Path(S.__file__).read_text()
    check("sampling script loads only the training set (no train=False / test access)",
          "train=False" not in src and '"test"' not in src and "load_data" not in src)
    x_tr, _ = S.training_images()
    ae_model, _ = S.load_frozen("ae16")
    with torch.no_grad():
        z = torch.cat([ae_model.encode(x_tr[i:i + 2000]) for i in range(0, 48000, 2000)]).numpy().astype(np.float64)
    m_np, C_np = z.mean(0), np.cov(z, rowvar=False)
    dm = np.abs(m_np - fit["mean"].numpy()).max(); dC = np.abs(C_np - fit["cov"].numpy()).max()
    check("independent NumPy re-fit gives the same mean and covariance", dm < 1e-4 and dC < 1e-3 * np.abs(C_np).max(),
          f"max |dm| {dm:.2e}, max |dC| {dC:.2e}")
    L = fit["chol"]
    ok_chol = torch.linalg.cholesky_ex(fit["cov"])[1].item() == 0
    check("no regularization needed: Cholesky of C succeeds and jitter_added = 0", ok_chol and fit["jitter_added"] == 0.0)
    check("L L^T reproduces C", torch.allclose(L @ L.T, fit["cov"], atol=1e-10))
    check("covariance positive definite", torch.linalg.eigvalsh(fit["cov"]).min().item() > 0,
          f"eigenvalues {rec['cov_eigenvalues_min_max'][0]:.3g} .. {rec['cov_eigenvalues_min_max'][1]:.3g}")

    # 3
    eps = torch.randn(64, 16, generator=torch.Generator().manual_seed(vaem.SAMPLE_SEED))
    check("eps is the fixed seed-2026 draw", torch.equal(codes["eps"], eps))
    check("VAE codes = eps", torch.equal(codes["z_vae"], eps))
    check("AE codes = m + eps L^T", torch.allclose(codes["z_ae"].double(), fit["mean"] + eps.double() @ L.T, atol=1e-5))
    for k in ("z_ae", "z_vae"):
        check(f"{k} finite", torch.isfinite(codes[k]).all().item())
    for k in ("ae", "vae"):
        x = smp[k]
        check(f"{k} samples: shape 64x1x28x28, finite, pixels in [0, 1]",
              tuple(x.shape) == (64, 1, 28, 28) and torch.isfinite(x).all().item() and x.min() >= 0 and x.max() <= 1,
              f"min {x.min().item():.4f}, max {x.max().item():.4f}")

    # 4
    with tempfile.TemporaryDirectory() as td:
        S.generate(Path(td))
        names = ["fit.pt", "codes.pt", "samples.pt", "ae_samples.png", "vae_samples.png", "sampling_record.json"]
        same = {n: h(Path(td) / n) == h(OUT / n) for n in names}
    check("regenerated files byte-identical", all(same.values()), ", ".join(n for n, v in same.items() if not v) or "all 6")
    info = json.loads((OUT / "run_info.json").read_text())
    check("run_info hashes match the saved files", all(h(OUT / n) == d for n, d in info["file_sha256"].items()))

    # 5
    old = torch.load(M2_DIR / "results/vae_latent16_seed42_es80/samples/best.pt", weights_only=False).cpu()
    d = (old - smp["vae"]).abs()
    check("VAE samples match the existing seed-42 VAE sample tensor (GPU vs CPU decoding)",
          d.max() < 2e-3 and d.mean() < 1e-4, f"max {d.max().item():.2e}, mean {d.mean().item():.2e}")

    # 6  (saved manifests in Milestone2/manifests/, verified with the same code as checks_manifests.py)
    for name, what in (("results_snapshot_4_before_test.sha256", "result files hashed before the test evaluation"),
                       ("final_results_before_report_v2.sha256", "final selection and test result files")):
        try:
            n, missing, changed = M.verify(name)
            check(f"{n} {what} unchanged ({name})", not missing and not changed,
                  f"missing {missing[:3]}, changed {changed[:3]}" if missing or changed else "")
        except FileNotFoundError as e:
            check(f"{what} unchanged", False, f"{e}; this check needs the saved manifest")
    finish()


def finish():
    """Write checks_sampling.json and exit with an error code if any check failed."""
    ok = all(r["passed"] for r in res)
    (OUT / "checks_sampling.json").write_text(json.dumps({"all_passed": ok, "checks": res}, indent=2))
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
