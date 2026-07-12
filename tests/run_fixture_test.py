"""
Fixture end-to-end test runner (Phase 0 verification).

Temporarily swaps data/manifest.csv with the fixture manifest, runs
Stages 2–7, then restores all production files. Crashes and errors
from individual stages are *expected*: they reproduce the QA-reported
bugs (Issues 4, 7, 8, 10, 12, etc.) and confirm the fixture exercises
the right code paths.

Run from the repo root:
    python tests/run_fixture_test.py

NOTE (Phase 1 flag): local_fits_path values in the fixture manifest are
absolute paths generated at fixture-creation time. Once Phase 1 lands
(relative-path manifest fix), re-generate the fixture manifest WITHOUT
the local_fits_path column so it tests the corrected code path instead.

Safe-to-restore files:
    data/manifest.csv          — committed; restored from .production_backup
    data/processed_spectra.npz — gitignored; moved aside and restored
    data/excluded_subclasses.csv — gitignored; moved aside and restored
    tensor/spectral_tensor.npz — gitignored; moved aside and restored
    tensor/block_map.csv       — gitignored; moved aside and restored
    results/*.csv              — committed; fixture rows APPENDED (Issue 2 in
                                 action); restored with git checkout after run
    eval/fig*.png              — committed; overwritten then restored with git
"""

from __future__ import annotations
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).parent.parent
FIXTURE_MANIFEST = Path(__file__).parent / "fixture_manifest.csv"

BACKUPS: list[tuple[Path, Path]] = [
    (REPO / "data/manifest.csv",              REPO / "data/manifest.csv.production_backup"),
    (REPO / "data/processed_spectra.npz",     REPO / "data/processed_spectra.npz.production_backup"),
    (REPO / "data/excluded_subclasses.csv",   REPO / "data/excluded_subclasses.csv.production_backup"),
    (REPO / "tensor/spectral_tensor.npz",     REPO / "tensor/spectral_tensor.npz.production_backup"),
    (REPO / "tensor/block_map.csv",           REPO / "tensor/block_map.csv.production_backup"),
]

GIT_RESTORE_PATHS = ["results/", "eval/"]   # restored with git checkout


def run_stage(label: str, script: Path) -> int:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO,
        capture_output=False,
    )
    elapsed = time.perf_counter() - t0
    rc = result.returncode
    status = "OK" if rc == 0 else f"FAILED (exit {rc})"
    print(f"\n  [{status}] {label} in {elapsed:.1f}s")
    return rc


def backup_files() -> None:
    print("\n--- Backing up production files ---")
    for src, bak in BACKUPS:
        if src.exists():
            shutil.copy2(src, bak)
            print(f"  backed up: {src.name}")
        else:
            print(f"  not present (skip): {src.name}")


def restore_files() -> None:
    print("\n--- Restoring production files ---")
    for src, bak in BACKUPS:
        if bak.exists():
            shutil.move(str(bak), str(src))
            print(f"  restored:  {src.name}")
    # Restore git-tracked files (results/ CSVs and eval/ PNGs)
    for path in GIT_RESTORE_PATHS:
        result = subprocess.run(
            ["git", "checkout", "--", path],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"  git-restored: {path}")
        else:
            print(f"  git-restore failed for {path}: {result.stderr.strip()}")


def main() -> None:
    print("=" * 60)
    print("  Fixture end-to-end test (Phase 0 verification)")
    print("  Fixture manifest:", FIXTURE_MANIFEST)
    print("=" * 60)

    if not FIXTURE_MANIFEST.exists():
        print("ERROR: fixture_manifest.csv not found. Run tests/make_fixture.py first.")
        sys.exit(1)

    backup_files()

    # Install fixture manifest
    shutil.copy2(FIXTURE_MANIFEST, REPO / "data/manifest.csv")
    print(f"\n  Installed fixture manifest ({FIXTURE_MANIFEST.name})")

    results: dict[str, int] = {}
    try:
        results["Stage 2: preprocess"] = run_stage(
            "Stage 2: preprocess.py",
            REPO / "data/preprocess.py",
        )
        results["Stage 3: build_tensor"] = run_stage(
            "Stage 3: build_tensor.py",
            REPO / "tensor/build_tensor.py",
        )
        # Stage 4 checkpoint uses N_SUBSET=100 but fixture has ~81 stars →
        # rng.choice(81, 100, replace=False) raises ValueError — expected
        # crash that demonstrates the lack of bounds checking (Issue 7 adjacency)
        results["Stage 4: stage4_checkpoint"] = run_stage(
            "Stage 4: stage4_checkpoint.py  [expected crash: N_SUBSET=100 > n_stars]",
            REPO / "methods/stage4_checkpoint.py",
        )
        results["Stage 5: run_comparison"] = run_stage(
            "Stage 5: run_comparison.py  [may trigger Issues 7, 8, 12]",
            REPO / "experiments/run_comparison.py",
        )
        results["Stage 6: equivalent_width_check"] = run_stage(
            "Stage 6: equivalent_width_check.py  [expected crash: Issue 4 hardcoded n_params assert]",
            REPO / "experiments/equivalent_width_check.py",
        )
        results["Stage 7: plots"] = run_stage(
            "Stage 7: plots.py  [may trigger Issue 12 stale-data rendering]",
            REPO / "eval/plots.py",
        )
    finally:
        restore_files()

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for label, rc in results.items():
        status = "OK " if rc == 0 else f"FAIL (exit {rc})"
        print(f"  [{status}]  {label}")

    n_fail = sum(1 for rc in results.values() if rc != 0)
    n_ok   = len(results) - n_fail
    print(f"\n  {n_ok}/{len(results)} stages exited 0; "
          f"{n_fail} crashed (see QA report for expected failures)")


if __name__ == "__main__":
    main()
