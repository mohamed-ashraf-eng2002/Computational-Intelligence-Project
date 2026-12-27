"""Checks for the undercomplete-versus-overcomplete study -> results/overcomplete/study/checks_overcomplete.json

1. every result file recorded in manifests/results_snapshot_5_before_overcomplete.sha256 is unchanged, and every file
   added since then lies under results/overcomplete/;
2. the earlier manifests (all except this study's own overcomplete_study.sha256) still verify (same code as
   checks_manifests.py) and the frozen selection record is unchanged;
3. each overcomplete run (L = 1024, seeds 42/123/2026) has its files and the shared settings (batch 128, Adam 1e-3,
   at most 80 epochs, patience 10, Milestone 1 split hash), and 1024 > 784 input pixels (overcomplete);
4. the parameter count matches the layer formula;
5. reloading each best.pt reproduces the logged validation BCE, and the best epoch is the minimum of history.csv;
6. the study table reproduces from the checkpoints; the noise MSE of one run is recomputed independently in float64 on
   the CPU, and the 99 %-variance component count is recomputed with NumPy;
7. the test set is not used (source code and summaries); all reported numbers are finite.
The detail text contains no timestamps or random values, so re-running gives the same JSON.

Usage (from the repository root):  .venv/bin/python Milestone2/checks/checks_overcomplete.py
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
import autoencoder as ae  # noqa: E402
import checks_manifests as cm  # noqa: E402
import overcomplete_study as oc  # noqa: E402
from common import M2_DIR, SPLIT_SHA256, check_split, get_device, load_data  # noqa: E402

R = M2_DIR / "results"
SNAP = M2_DIR / "manifests" / "results_snapshot_5_before_overcomplete.sha256"
OUT = R / "overcomplete" / "study"
SEEDS = (42, 123, 2026)
res, ok = [], True


def check(name, passed, detail):
    """Store one check result (pass/fail with a detail text) and print it."""
    global ok
    ok &= bool(passed)
    res.append({"check": name, "passed": bool(passed), "detail": detail})
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")


def sha(p):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    """Check the overcomplete study: earlier results unchanged, runs valid, numbers recomputed, test set unused."""
    # 1 earlier results unchanged, additions only under overcomplete/
    if not SNAP.exists():
        check("results before the study unchanged", False, f"required manifest missing: {SNAP.relative_to(M2_DIR.parent)}")
    else:
        before = dict(line.split()[::-1] for line in SNAP.read_text().splitlines())
        changed = [p for p in before if (R / p).exists() and sha(R / p) != before[p]]
        removed = [p for p in before if not (R / p).exists()]
        now = {"./" + str(p.relative_to(R)) for p in R.rglob("*") if p.is_file()}
        added = sorted(now - set(before))
        outside = [p for p in added if not p.startswith("./overcomplete/")]
        check("results before the study unchanged", not changed and not removed and not outside,
              f"{len(before)} files byte-identical (changed: {changed or 'none'}; removed: {removed or 'none'}); "
              f"{len(added)} files added, all under results/overcomplete/ ({'yes' if not outside else outside})")

    # 2 earlier manifests and the frozen selection
    bad = {}
    earlier = [n for n in cm.MANIFESTS if n != "overcomplete_study.sha256"]   # this study's own list is written after these checks
    for name in earlier:
        try:
            n, missing, changed = cm.verify(name)
            if missing or changed:
                bad[name] = (missing, changed)
        except FileNotFoundError as e:
            bad[name] = str(e)
    check("earlier manifests verify", not bad, f"{len(earlier)} manifests; problems: {bad or 'none'}")

    device = get_device()
    data = load_data(device)
    facts = check_split(data)
    xva = data["val"][0]

    # 3-5 the new runs
    table = list(csv.DictReader(open(OUT / "overcomplete_table.csv")))
    for seed in SEEDS:
        d = oc.run_dir(1024, seed)
        files = all((d / f).exists() for f in ("best.pt", "history.csv", "summary.json"))
        s = json.loads((d / "summary.json").read_text())
        settings = (s["latent_dim"] == 1024 > 784 and s["seed"] == seed and s["batch_size"] == 128 and s["epochs"] == 80
                    and s["patience"] == 10 and s["lr"] == 1e-3 and s["optimizer"] == "Adam" and s["test_set_used"] is False
                    and s["split"]["split_sha256"] == SPLIT_SHA256 == facts["split_sha256"])
        check(f"seed {seed}: files and settings", files and settings,
              f"{d.relative_to(M2_DIR)}: latent 1024 (> 784 pixels), batch 128, Adam 1e-3, max 80, patience 10, split hash ok")
        model, ck, _, _ = oc.load(1024, seed, device)
        n_par = sum(p.numel() for p in model.parameters())
        L = 1024
        formula = (9 * 1 + 1) * 32 + (9 * 32 + 1) * 64 + (3136 + 1) * L + (L + 1) * 3136 + (9 * 64 + 1) * 32 + (9 * 32 + 1)
        check(f"seed {seed}: parameter count", n_par == s["parameters"] == formula, f"{n_par:,} parameters")
        hist = list(csv.DictReader(open(d / "history.csv")))
        best_row = min(hist[1:], key=lambda h: float(h["val_bce"]))
        bce, _ = ae.evaluate(model, xva)
        check(f"seed {seed}: checkpoint reload and best epoch",
              abs(bce - ck["val_bce"]) < 1e-3 and int(best_row["epoch"]) == ck["epoch"] == s["best_epoch"],
              f"reloaded val BCE {bce:.4f} vs logged {ck['val_bce']:.4f}; best epoch {ck['epoch']} = history minimum")
        row = next(r for r in table if int(r["latent_dim"]) == 1024 and int(r["seed"]) == seed)
        check(f"seed {seed}: study table reproduces", abs(float(row["val_bce"]) - bce) < 1e-6,
              f"table {float(row['val_bce']):.4f}, recomputed {bce:.4f}")

    # 6 independent recomputation (seed 42)
    model, _, _, _ = oc.load(1024, 42, torch.device("cpu"))
    model = model.double()
    noise = torch.rand(oc.N_NOISE, 1, 28, 28, generator=torch.Generator().manual_seed(oc.NOISE_SEED)).double()
    with torch.no_grad():
        mse64 = sum(((model(noise[i:i + 250]) - noise[i:i + 250]) ** 2).sum().item() for i in range(0, len(noise), 250)) / (len(noise) * 784)
        codes = torch.cat([model.encode(xva[i:i + 2000].cpu().double()) for i in range(0, len(xva), 2000)]).numpy()
    row = next(r for r in table if int(r["latent_dim"]) == 1024 and int(r["seed"]) == 42)
    check("noise MSE recomputed in float64 (seed 42)", abs(mse64 - float(row["noise_mse"])) < 1e-5,
          f"table {float(row['noise_mse']):.6f}, float64 CPU {mse64:.6f}")
    c = codes - codes.mean(0)
    sv = np.linalg.svd(c, compute_uv=False) ** 2
    k = int(np.searchsorted(np.cumsum(sv) / sv.sum(), 0.99) + 1)
    check("code components recomputed with NumPy (seed 42)", abs(k - int(row["code_components_99"])) <= 1,
          f"table {row['code_components_99']}, NumPy {k} (float32 vs float64 encoder may differ by at most 1)")

    # 7 test set unused, finite numbers
    srcs = [M2_DIR / "experiments" / "overcomplete_study.py", M2_DIR / "models" / "autoencoder.py"]
    check("test set unused", all('data["test"]' not in p.read_text() for p in srcs)
          and json.loads((OUT / "overcomplete_results.json").read_text())["test_set_used"] is False,
          "overcomplete_study.py and autoencoder.py never read data['test']; results record test_set_used = false")
    nums = [float(r[k]) for r in table for k in ("val_bce", "val_mse", "val_mae", "noise_mse")]
    check("all reported numbers finite", all(math.isfinite(v) for v in nums) and len(table) == 12,
          f"{len(table)} runs (L = 2, 16, 64, 1024 x 3 seeds), {len(nums)} values")

    (OUT / "checks_overcomplete.json").write_text(json.dumps({"all_passed": ok, "checks": res}, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
