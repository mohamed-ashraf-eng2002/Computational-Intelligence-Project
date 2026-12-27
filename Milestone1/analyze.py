"""Verify the reproduced Phase One runs and rebuild the report tables from raw CSVs.

Usage:  .plotenv/bin/python analyze.py
Reads results/ and artifacts/ only. Writes tables/ and manifest/.
The final optimizer is recommended from VALIDATION data only; test accuracy is
reported afterwards as a final evaluation and never used for selection.
"""
import hashlib
import json
from pathlib import Path

import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv   # test the analysis on results_smoke/ (meaningless numbers)
RES = ROOT / ("results_smoke" if SMOKE else "results")
ART, OUT, MAN = ROOT / "artifacts", ROOT / ("tables_smoke" if SMOKE else "tables"), ROOT / ("manifest_smoke" if SMOKE else "manifest")
OPTS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"]
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
D = dict(momentum=0.9, beta1=0.9, beta2=0.999, rho=0.9, batch_size=128, act="tanh", seed=42)


def expected_runs(best):
    """The exact plan in phase1.py main(): (study, opt, lr, overrides, epochs)."""
    plan = []
    E15, E30 = (2, 2) if SMOKE else (15, 30)   # phase1.py --smoke runs every study for 2 epochs
    for o in OPTS:
        for lr in LR_GRID:
            plan.append(("lr", o, lr, {}, E15))
    for o in ["momentum", "nesterov"]:
        for b in [0.0, 0.5, 0.9, 0.99]:
            plan.append(("momentum", o, best[o], {"momentum": b}, E15))
    for b1 in [0.0, 0.9]:
        plan.append(("momentum", "adam", best["adam"], {"beta1": b1}, E15))
    plan.append(("adaptive", "adagrad", best["adagrad"], {}, E15))
    for r in [0.9, 0.99, 0.999]:
        plan.append(("adaptive", "rmsprop", best["rmsprop"], {"rho": r}, E15))
    for b2 in [0.99, 0.999]:
        plan.append(("adaptive", "adam", best["adam"], {"beta2": b2}, E15))
    for o in OPTS:
        for bs in [32, 128, 512]:
            plan.append(("batch", o, best[o], {"batch_size": bs}, E15))
    for seed in [42, 123, 2026]:
        for o in OPTS:
            plan.append(("main", o, best[o], {"seed": seed}, E30))
    for act in ["tanh", "elu"]:
        for o in ["sgd", "adam"]:
            plan.append(("activation", o, best[o], {"act": act}, E15))
    return plan


def sha(p):
    """SHA-256 hash of a file (used for the manifest)."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(study):
    """Read a study's summary.csv and attach every run's per-epoch history."""
    df = pd.read_csv(RES / study / "summary.csv")
    df["history"] = [pd.read_csv(RES / study / f) for f in df["run_file"]]
    return df


def verify(best):
    """Check that every planned run exists exactly once, with the right epochs and test use.

    Returns the loaded studies, an inventory table, a list of problems and the number of planned runs.
    """
    plan = expected_runs(best)
    studies = {s: load(s) for s in ["lr", "momentum", "adaptive", "batch", "main", "activation"]}
    problems, rows = [], []
    for study, opt, lr, over, epochs in plan:
        cfg = dict(D, **over)
        df = studies[study]
        m = df[(df.optimizer == opt) & (df.lr.sub(lr).abs() < 1e-12) & (df.batch_size == cfg["batch_size"])
               & (df.momentum == cfg["momentum"]) & (df.beta1 == cfg["beta1"]) & (df.beta2 == cfg["beta2"])
               & (df.rho == cfg["rho"]) & (df.act == cfg["act"]) & (df.seed == cfg["seed"])]
        tag = f"{study}: {opt} lr={lr:g} {over}"
        if len(m) != 1:
            problems.append(f"{tag}: found {len(m)} matching runs (expected 1)")
            continue
        r = m.iloc[0]
        h = r.history
        ok_epochs = (r.epochs_run == epochs and not r.diverged) or (r.diverged and r.epochs_run <= epochs)
        if not ok_epochs:
            problems.append(f"{tag}: epochs_run={r.epochs_run}, expected {epochs}")
        if len(h) != r.epochs_run or list(h.epoch) != list(range(1, r.epochs_run + 1)):
            problems.append(f"{tag}: per-epoch CSV has {len(h)} rows / non-sequential epochs")
        has_test = pd.notna(r.test_acc) and str(r.test_acc) != ""
        if has_test != (study == "main" and not r.diverged):
            problems.append(f"{tag}: test evaluated={has_test} (expected only in main)")
        rows.append(dict(study=study, optimizer=opt, lr=lr, overrides=json.dumps(over), expected_epochs=epochs,
                         epochs_run=int(r.epochs_run), diverged=int(r.diverged), seed=int(r.seed),
                         batch_size=int(r.batch_size), act=r.act, run_file=r.run_file))
    total = sum(len(df) for df in studies.values())
    if total != len(plan):
        problems.append(f"summary files hold {total} runs, plan has {len(plan)} (extra or duplicate runs)")
    return studies, pd.DataFrame(rows), problems, len(plan)


def ms(x, d=4, scale=1.0):
    """Format a column as 'mean ± std' (population std, as in the report)."""
    x = pd.to_numeric(x, errors="coerce").dropna() * scale
    return f"{x.mean():.{d}f} ± {x.std(ddof=0):.{d}f}" if len(x) else "-"


def main():
    """Verify the runs, write the report tables, the validation-only recommendation and the manifest."""
    OUT.mkdir(exist_ok=True)
    MAN.mkdir(exist_ok=True)
    best = json.loads((ART / ("best_lr_smoke.json" if SMOKE else "best_lr.json")).read_text())
    studies, runs, problems, n_plan = verify(best)
    runs.to_csv(OUT / "run_inventory.csv", index=False)

    # Table 5: best LR per optimizer (Study 1, seed 42, lowest final val loss among non-diverged)
    lr = studies["lr"]
    t5 = []
    for o in OPTS:
        d = lr[(lr.optimizer == o) & (lr.diverged == 0)]
        r = d.loc[d.final_val_loss.astype(float).idxmin()]
        edge = r.lr in (LR_GRID[0], LR_GRID[-1])
        t5.append(dict(optimizer=o, best_lr=r.lr, val_loss_15ep=r.final_val_loss, val_acc_15ep=r.final_val_acc,
                       at_grid_edge=edge, diverged_lrs=",".join(f"{v:g}" for v in lr[(lr.optimizer == o) & (lr.diverged == 1)].lr)))
    pd.DataFrame(t5).to_csv(OUT / "table5_best_lr.csv", index=False)
    lr[["optimizer", "lr", "diverged", "epochs_run", "final_val_loss", "final_val_acc"]].sort_values(
        ["optimizer", "lr"]).to_csv(OUT / "study1_lr_grid.csv", index=False)

    # Tables 6 and 7: main comparison, mean ± std (ddof=0) over seeds
    mn = studies["main"]
    t6, t7 = [], []
    for o in OPTS:
        d = mn[mn.optimizer == o]
        gap = d.final_val_loss.astype(float) - d.final_train_loss.astype(float)
        reached = pd.to_numeric(d.epoch_to_85, errors="coerce")
        t6.append({"optimizer": o, "lr": d.lr.iloc[0], "val_acc_pct": ms(d.final_val_acc, 2, 100),
                   "test_acc_pct": ms(d.test_acc, 2, 100), "final_train_loss": ms(d.final_train_loss, 3),
                   "final_val_loss": ms(d.final_val_loss, 3), "best_val_loss": ms(d.best_val_loss, 3),
                   "best_epoch_mean": round(d.best_epoch.mean(), 1)})
        t7.append({"optimizer": o, "epochs_to_85": ms(reached, 1),
                   "seeds_reaching_85": f"{reached.notna().sum()}/{len(d)}",
                   "stability_std_last5": ms(d.stability_std_last5, 4), "gen_gap_val_minus_train": ms(gap, 3),
                   "time_per_epoch_s": ms(d.mean_epoch_time_s, 2), "peak_gpu_mem_mb": ms(d.peak_gpu_mem_mb, 1),
                   "diverged_runs": int(d.diverged.sum())})
    pd.DataFrame(t6).to_csv(OUT / "table6_main_accuracy_loss.csv", index=False)
    pd.DataFrame(t7).to_csv(OUT / "table7_speed_stability_cost.csv", index=False)

    # Validation-only recommendation: lowest mean (over 3 seeds) of the minimum validation loss
    # across the 30 epochs (the early-stopping criterion). Ties = mean difference smaller than
    # the larger of the two seed standard deviations.
    sel = mn.groupby("optimizer").agg(mean_best_val_loss=("best_val_loss", "mean"),
                                      std_best_val_loss=("best_val_loss", lambda s: s.std(ddof=0)),
                                      mean_best_epoch=("best_epoch", "mean"),
                                      mean_final_val_acc=("final_val_acc", "mean")).sort_values("mean_best_val_loss")
    sel.to_csv(OUT / "selection_validation_only.csv")
    winner = sel.index[0]
    ties = [o for o in sel.index[1:] if sel.loc[o, "mean_best_val_loss"] - sel.loc[winner, "mean_best_val_loss"]
            < max(sel.loc[o, "std_best_val_loss"], sel.loc[winner, "std_best_val_loss"])]
    test = mn.groupby("optimizer").test_acc.agg(["mean", lambda s: s.std(ddof=0)])
    test.columns = ["mean_test_acc", "std_test_acc"]
    rec = {"metric": "mean over seeds {42,123,2026} of the minimum validation loss within 30 epochs (main study)",
           "tie_rule": "an optimizer is a statistical tie if its mean differs from the winner's by less than the larger seed std",
           "recommended": winner, "lr": float(best[winner]), "statistical_ties": ties,
           "ranking": sel.round(5).reset_index().to_dict("records"),
           "final_evaluation_test_acc_epoch30": test.round(5).reset_index().to_dict("records"),
           "note": "test accuracy was NOT used for selection; it is the epoch-30 model, not an early-stopped one"}
    (OUT / "recommendation.json").write_text(json.dumps(rec, indent=2))

    # Other studies, condensed
    for s in ["momentum", "adaptive", "batch", "activation"]:
        df = studies[s]
        df.drop(columns=["history"]).to_csv(OUT / f"study_{s}_summary.csv", index=False)

    # Manifest: hashes of everything the results depend on
    files = sorted([*ART.glob("*.pt"), *ART.glob("*.json"), *RES.rglob("*.csv"),
                    ROOT / "phase1.py", ROOT / "make_plots.py", ROOT / "analyze.py", ROOT / "run_all.sh"])
    files = [f for f in files if ("smoke" in str(f)) == SMOKE or f.parent == ROOT]
    with open(MAN / "sha256.txt", "w") as f:
        for p in files:
            f.write(f"{sha(p)}  {p.relative_to(ROOT)}\n")

    print(f"Planned runs: {n_plan} | found: {len(runs)} | problems: {len(problems)}")
    for p in problems:
        print("  PROBLEM:", p)
    print("Diverged runs:", runs[runs.diverged == 1][["study", "optimizer", "lr", "overrides", "epochs_run"]]
          .to_string(index=False) if runs.diverged.any() else "none")
    print("\nTable 5 (best LR, Study 1):\n", pd.DataFrame(t5).to_string(index=False))
    print("\nTable 6 (main, mean ± std over 3 seeds):\n", pd.DataFrame(t6).to_string(index=False))
    print("\nTable 7:\n", pd.DataFrame(t7).to_string(index=False))
    print("\nValidation-only selection:\n", sel.round(4).to_string())
    print(f"\nRecommended: {winner} (lr={best[winner]}); statistical ties: {ties or 'none'}")
    print("\nFinal evaluation (test acc, epoch 30):\n", test.round(4).to_string())


if __name__ == "__main__":
    main()
