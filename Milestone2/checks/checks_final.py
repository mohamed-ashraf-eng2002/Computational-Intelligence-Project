"""Checks for the frozen selection and the one-time test evaluation.

  - selection record unchanged since freezing (sha256), written before the test results;
  - every frozen checkpoint file still has its recorded sha256, and test_results.json lists exactly the frozen
    checkpoints and hashes (9 rows: 3 configurations x 3 seeds, each once);
  - metric definitions: on the VALIDATION set (the test set is not evaluated again), evaluate_frozen() for all 9
    checkpoints reproduces (a) the logged validation values and (b) an independent float64 implementation of
    BCE / MSE / MAE and of the VAE's sampled-z BCE, KL and BCE + KL with the same fixed noise;
  - internal consistency of the test rows (BCE + KL = sampled BCE + KL; two code paths for VAE z = mu metrics agree);
  - test_eval.py contains no optimizer / training / checkpoint writing;
  - the frozen selection record matches its freeze-time manifest (manifests/selection_record_at_freeze.sha256);
  - all training results unchanged (manifests/results_snapshot_4_before_test.sha256, 633 files) and no file added or
    removed outside results/final, except the explicitly documented outputs of the later AE/VAE sampling stage
    (ae_vae_sampling.py, results/sampling_ae_vae/, listed in LATER_ADDITIONS); those must be exactly the listed files and
    match the sha256 values in their own run_info.json (checks_sampling.json is a regenerated check report);
    and the documented outputs of the later validation-only overcomplete study (results/overcomplete/), which must be
    exactly the files listed in manifests/overcomplete_study.sha256 with the same sha256 values.
-> results/final/checks_final.json

Usage (from the repository root):
    .venv/bin/python Milestone2/checks/checks_final.py [--before <sha256 list of results/ made before the test evaluation>]
    (default: Milestone2/manifests/results_snapshot_4_before_test.sha256)
"""
import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("models", "experiments", "checks")]
from common import M2_DIR, check_split, get_device, load_data, sha256  # noqa: E402
from test_eval import OUT, RECORD, RECORD_SHA256, evaluate_frozen, load_frozen  # noqa: E402

R = M2_DIR / "results"
MANIFESTS = M2_DIR / "manifests"
# files added to results/ after the test evaluation, by the documented sampling stage (no training, no test data)
LATER_ADDITIONS = {f"./sampling_ae_vae/{n}" for n in ("ae_samples.png", "vae_samples.png", "codes.pt", "fit.pt", "samples.pt",
                                                     "sampling_record.json", "run_info.json", "checks_sampling.json")}
# files added later by the validation-only overcomplete study (models/autoencoder.py --latent 1024, overcomplete_study.py)
OVERCOMPLETE_MANIFEST = MANIFESTS / "overcomplete_study.sha256"


@torch.no_grad()
def manual_metrics(model, x, is_vae, bs=2000, noise_seed=1234):
    """Independent float64 implementation (log clamped at -100 as in PyTorch's BCE definition)."""
    n = len(x)
    tot = {"recon_bce": 0.0, "sse": 0.0, "sae": 0.0, "sampled_bce": 0.0, "kl": 0.0}
    g = torch.Generator(device=x.device).manual_seed(noise_seed)
    lg = lambda p: torch.clamp(torch.log(p), min=-100)
    for i in range(0, n, bs):
        xb = x[i:i + bs]
        t = xb.double()
        if is_vae:
            mu, logvar = model.encode(xb)
            p = model.decode(mu).double()
            eps = torch.randn(mu.shape, device=mu.device, generator=g)
            ps = model.decode(mu + torch.exp(0.5 * logvar) * eps).double()
            tot["sampled_bce"] += float(-(t * lg(ps) + (1 - t) * lg(1 - ps)).sum())
            m, lv = mu.double(), logvar.double()
            tot["kl"] += float((-0.5 * (1 + lv - m ** 2 - lv.exp())).sum())
        else:
            p = model(xb).double()
        tot["recon_bce"] += float(-(t * lg(p) + (1 - t) * lg(1 - p)).sum())
        tot["sse"] += float(((p - t) ** 2).sum())
        tot["sae"] += float((p - t).abs().sum())
    out = {"recon_bce": tot["recon_bce"] / n, "mse_per_pixel": tot["sse"] / (n * 784), "mae_per_pixel": tot["sae"] / (n * 784)}
    if is_vae:
        out.update(sampled_bce=tot["sampled_bce"] / n, kl=tot["kl"] / n, bce_plus_kl=(tot["sampled_bce"] + tot["kl"]) / n)
    return out


def main():
    """Check the frozen selection and the one-time test evaluation, and that earlier results are unchanged."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default=str(MANIFESTS / "results_snapshot_4_before_test.sha256"))
    args = ap.parse_args()
    device = get_device()
    res, ok = {}, True

    def record(name, passed, detail):
        """Store one check result (pass/fail with a detail text) and print it."""
        nonlocal ok
        ok &= bool(passed)
        res[name] = {"pass": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    rec = json.loads(RECORD.read_text())
    tr = json.loads((OUT / "test_results.json").read_text())
    t_rec = datetime.datetime.fromisoformat(rec["written_at"])
    t_test = datetime.datetime.fromisoformat(tr["evaluated_at"])
    record("selection frozen before test", sha256(RECORD) == RECORD_SHA256 == tr["selection_record_sha256"] and t_rec < t_test,
           f"selection_record.json sha256 {RECORD_SHA256[:16]}... unchanged; written {rec['written_at']}, test evaluated {tr['evaluated_at']}")

    expected = {(k, s): c["checkpoints"][str(s)] for k, c in rec["configurations"].items() for s in rec["seeds"]}
    rows = {(r["config"], r["seed"]): r for r in tr["rows"]}
    files_ok = all(sha256(M2_DIR / c["checkpoint"]) == c["best_pt_sha256"] for c in expected.values())
    rows_ok = len(tr["rows"]) == 9 and set(rows) == set(expected) and all(
        rows[k]["checkpoint"] == c["checkpoint"] and rows[k]["best_pt_sha256"] == c["best_pt_sha256"] for k, c in expected.items())
    record("test evaluation read exactly the frozen checkpoints", files_ok and rows_ok,
           "9 rows (ae16 / vae16 / ae64 x seeds 42, 123, 2026), each once; every row's checkpoint path and loaded-bytes sha256 "
           "equal the frozen record; checkpoint files unchanged")
    with open(OUT / "test_results_per_seed.csv") as f:
        csv_rows = list(csv.DictReader(f))
    record("per-seed CSV matches JSON", len(csv_rows) == 9 and all(abs(float(c["recon_bce"]) - rows[(c["config"], int(c["seed"]))]["recon_bce"]) < 1e-9 for c in csv_rows),
           "test_results_per_seed.csv has the same 9 rows as test_results.json")

    v = [rows[("vae16", s)] for s in rec["seeds"]]
    record("test rows internally consistent",
           all(abs(r["bce_plus_kl"] - r["sampled_bce"] - r["kl"]) < 1e-5 and abs(r["recon_bce"] - r["check_bce_mean_z"]) < 1e-5
               and abs(r["mse_per_pixel"] - r["check_mse_mean_z"]) < 1e-8 for r in v),
           "VAE: BCE + KL = sampled BCE + KL; z = μ BCE and MSE agree between evaluate_frozen() and vae.evaluate()")

    data = load_data(device)
    check_split(data)
    xva = data["val"][0]
    worst = {"logged": 0.0, "manual": 0.0}
    for (key, seed), c in expected.items():
        m, ck, _ = load_frozen(key, rec["configurations"][key], seed, device)
        mine = evaluate_frozen(m, xva, key == "vae16")
        man = manual_metrics(m, xva, key == "vae16")
        h = list(csv.DictReader(open(M2_DIR / c["directory"] / "history.csv")))
        best = next(r for r in h if int(r["epoch"]) == ck["epoch"])
        if key == "vae16":
            pairs = [(mine["recon_bce"], best["val_bce_mean_z"]), (mine["mse_per_pixel"], best["val_mse_mean_z"]),
                     (mine["sampled_bce"], best["val_bce"]), (mine["kl"], best["val_kl"]), (mine["bce_plus_kl"], best["val_total"])]
        else:
            pairs = [(mine["recon_bce"], best["val_bce"]), (mine["mse_per_pixel"], best["val_mse"])]
            if "val_mae" in best:
                pairs.append((mine["mae_per_pixel"], best["val_mae"]))
        # logged values are rounded: allow half a unit in the last logged decimal (+ 1e-9)
        half = lambda b: 0.5 * 10 ** -(len(b.split(".")[1]) if "." in b else 0) + 1e-9
        worst["logged"] = max(worst["logged"], max(abs(a - float(b)) / half(b) for a, b in pairs))
        worst["manual"] = max(worst["manual"], max(abs(mine[k] - man[k]) / abs(man[k]) for k in man))
    record("metric definitions (validation set)", worst["logged"] <= 1.0 and worst["manual"] < 1e-5,
           f"for all 9 frozen checkpoints evaluate_frozen() reproduces the logged validation values at the best epoch "
           f"(largest difference = {worst['logged']:.2f} x half a unit of the last logged decimal, i.e. equal up to rounding) and an independent float64 implementation of BCE/image, "
           f"MSE/pixel, MAE/pixel, sampled-z BCE, KL and BCE + KL with the same noise (max relative difference {worst['manual']:.1e})")

    src = (M2_DIR / "experiments" / "test_eval.py").read_text()
    record("no training in test evaluation", not any(s in src for s in ("optim", ".backward(", "torch.save(", "train(")),
           "test_eval.py has no optimizer, backward pass or torch.save; models are only evaluated")

    fz = MANIFESTS / "selection_record_at_freeze.sha256"
    if not fz.exists():
        record("selection record matches freeze-time manifest", False, f"required manifest missing: {fz.relative_to(M2_DIR.parent)}")
    else:
        frozen = [line.split(None, 1) for line in fz.read_text().splitlines()]
        record("selection record matches freeze-time manifest",
               all(sha256(M2_DIR.parent / p.strip()) == d for d, p in frozen),
               f"{len(frozen)} files ({', '.join(Path(p.strip()).name for _, p in frozen)}) equal {fz.name}")

    bf = Path(args.before)
    if not bf.exists():
        record("training results unaffected", False, f"required manifest missing: {bf}")
    else:
        before = dict(line.split()[::-1] for line in bf.read_text().splitlines())
        removed = sorted(p for p in before if not (R / p).exists())
        changed = [p for p in before if (R / p).exists() and hashlib.sha256((R / p).read_bytes()).hexdigest() != before[p]]
        now = {"./" + str(p.relative_to(R)) for p in R.rglob("*") if p.is_file()}
        added = sorted(p for p in now - set(before) if not p.startswith("./final/"))
        oc_listed = dict(line.split()[::-1] for line in OVERCOMPLETE_MANIFEST.read_text().splitlines()) \
            if OVERCOMPLETE_MANIFEST.exists() else {}
        oc_added = [p for p in added if p.startswith("./overcomplete/")]
        oc_bad = [p for p in oc_added if p not in oc_listed or sha256(R / p) != oc_listed[p]]
        oc_missing = sorted(set(oc_listed) - set(oc_added))
        added = [p for p in added if not p.startswith("./overcomplete/")]
        undocumented = [p for p in added if p not in LATER_ADDITIONS]
        later = [p for p in added if p in LATER_ADDITIONS]
        info = json.loads((R / "sampling_ae_vae" / "run_info.json").read_text()) if "./sampling_ae_vae/run_info.json" in later else {}
        bad_later = [p for p in later if Path(p).name in info.get("file_sha256", {})
                     and sha256(R / p) != info["file_sha256"][Path(p).name]]
        missing_later = sorted(LATER_ADDITIONS - set(later))
        record("training results unaffected", not changed and not removed and not undocumented and not bad_later and not missing_later
               and not oc_bad and not oc_missing,
               f"{len(before)} result files from before the test evaluation byte-identical (changed: {changed or 'none'}; "
               f"removed: {removed or 'none'}); files added outside results/final: {len(later)} documented sampling-stage files "
               f"(hashes match run_info.json: {'yes' if not bad_later else bad_later}; missing: {missing_later or 'none'}); "
               f"{len(oc_added)} documented overcomplete-study files (match manifests/overcomplete_study.sha256: "
               f"{'yes' if not oc_bad and not oc_missing else (oc_bad, oc_missing)}); "
               f"undocumented additions: {undocumented or 'none'}")

    (OUT / "checks_final.json").write_text(json.dumps(res, indent=2))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
