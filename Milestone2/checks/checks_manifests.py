"""Verify the saved sha256 manifests in Milestone2/manifests/ against the files on disk.

The manifests are byte-for-byte copies of hash lists written during the study (see manifests/README.md). Each line is
"<sha256>  <path>"; paths are relative to the base folder given in MANIFESTS below. A missing manifest, a missing file
or a changed file is a failure. Writes manifests/checks_manifests.json.

Usage (from the repository root):  .venv/bin/python Milestone2/checks/checks_manifests.py
"""
import hashlib
import json
import sys
from pathlib import Path

M2 = Path(__file__).resolve().parents[1]
REPO = M2.parent
DIR = M2 / "manifests"
# manifest file -> folder its paths are relative to
# Each manifest and the folder its paths are relative to
MANIFESTS = {
    "results_snapshot_1_2026-12-22T0010.sha256": M2 / "results",
    "results_snapshot_2_before_b1.sha256": M2 / "results",
    "results_snapshot_3_before_b2.sha256": M2 / "results",
    "results_snapshot_4_before_test.sha256": M2 / "results",
    "selection_record_at_freeze.sha256": REPO,
    "final_results_before_report_v2.sha256": REPO,
    "results_snapshot_5_before_overcomplete.sha256": M2 / "results",
    "overcomplete_study.sha256": M2 / "results",
}


def sha256(p):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_manifest(name):
    """Return {path: sha256}; raise FileNotFoundError with a clear message if the manifest is missing."""
    p = DIR / name
    if not p.exists():
        raise FileNotFoundError(f"required manifest missing: {p.relative_to(REPO)}")
    out = {}
    for line in p.read_text().splitlines():
        digest, path = line.split(None, 1)
        out[path.strip()] = digest
    return out


def verify(name, base=None):
    """Return (n_files, missing, changed) for one manifest."""
    base = base or MANIFESTS[name]
    entries = read_manifest(name)
    missing = [f for f in entries if not (base / f).exists()]
    changed = [f for f, d in entries.items() if (base / f).exists() and sha256(base / f) != d]
    return len(entries), missing, changed


def main():
    """Verify every manifest, write checks_manifests.json and exit with an error code on any failure."""
    res, ok = [], True
    # A manifest passes if none of its files is missing or has a different hash
    for name in MANIFESTS:
        try:
            n, missing, changed = verify(name)
            passed = not missing and not changed
            detail = f"{n} files; missing {len(missing)}; changed {len(changed)}"
            extra = {"missing": missing, "changed": changed}
        except FileNotFoundError as e:
            passed, detail, extra = False, str(e), {}
        ok &= passed
        res.append({"manifest": name, "passed": passed, "detail": detail, **extra})
        print(("PASS " if passed else "FAIL ") + f"{name}: {detail}")
        for k in ("missing", "changed"):
            for f in extra.get(k, [])[:10]:
                print(f"      {k}: {f}")
    (DIR / "checks_manifests.json").write_text(json.dumps({"all_passed": ok, "results": res}, indent=2))
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
