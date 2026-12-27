# sha256 manifests

The first six files are byte-for-byte copies of hash lists written during the study (2026-12-22, local time). They were
kept in a temporary folder at the time and copied here unchanged so the "results unchanged" checks are portable. The
last two were written here directly for the later overcomplete study (2026-12-25). Verify with
`.venv/bin/python Milestone2/checks/checks_manifests.py` (also used by `checks_sampling.py`; a missing manifest is a failure).

| File | Written | Lines | Paths relative to | Content |
|---|---|---|---|---|
| `results_snapshot_1_2026-12-22T0010.sha256` | 00:10 | 50 | `Milestone2/results/` | earliest snapshot of the result files (stage not recorded in the file) |
| `results_snapshot_2_before_b1.sha256` | 00:31 | 141 | `Milestone2/results/` | all result files before the Part B.1 runs |
| `results_snapshot_3_before_b2.sha256` | 00:54 | 217 | `Milestone2/results/` | all result files before the Part B.2 runs |
| `results_snapshot_4_before_test.sha256` | 01:27 | 633 | `Milestone2/results/` | all result files before the one-time test evaluation |
| `selection_record_at_freeze.sha256` | 01:27 | 2 | repository root | the frozen selection record (`.json`, `.md`) |
| `final_results_before_report_v2.sha256` | 02:05 | 4 | repository root | `results/final/` selection record, test results and test checks, before the AE/VAE sampling step |
| `results_snapshot_5_before_overcomplete.sha256` | 12-25 | 647 | `Milestone2/results/` | all result files before the overcomplete study |
| `overcomplete_study.sha256` | 12-25 | 26 | `Milestone2/results/` | every file of `results/overcomplete/` (3 runs, study tables and figures, its check report) |

`final_results_before_report_v2.sha256` keeps its original name; report v2 was a draft that has since been replaced
by the final report v5.

The time is the file modification time of each copy (preserved with `cp -p`). A manifest only proves that the listed
files are unchanged since it was written; files created later are not covered by it.
`checks_manifests.json` is written by the verifier.
