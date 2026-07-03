"""
End-to-end reproduction script for:
  Tucker Decomposition vs. PCA for SDSS Stellar Spectra Compression

Runs Stages 1-7 in order. Expected total runtime on a modern laptop:
  - First run (downloading ~3000 FITS files from SDSS): ~3-4 hours
    (dominated by network I/O; ~25 min download + ~45 min for the sweeps)
  - With FITS cache already present: ~60-75 min
  - With processed_spectra.npz and spectral_tensor.npz already present: ~30-45 min

Pre-requisites:
  pip install -r requirements.txt   (Python 3.10+ recommended)

The SDSS data manifest (data/manifest.csv) is included in the repository.
If data/fits_cache/ is empty or absent, Stage 1 will re-download the 3000
SDSS DR17 spectra from the SDSS server (~438 MB total). If they are already
present, Stage 1 skips the network calls.

All results are written to results/ and eval/; pre-computed results CSVs
are included in the repository and will be overwritten by this script.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent


def run(script: Path, desc: str) -> float:
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"  Script: {script.relative_to(ROOT)}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"\n[FAILED] {desc} exited with code {result.returncode}. Stopping.")
        sys.exit(result.returncode)
    print(f"\n[OK] {desc} completed in {elapsed:.0f}s")
    return elapsed


def main():
    stages = [
        (ROOT / "data" / "fetch_sdss.py",
         "Stage 1: fetch SDSS DR17 spectra (uses manifest.csv; skips already-cached files)"),
        (ROOT / "data" / "preprocess.py",
         "Stage 2: preprocess spectra (sky-line masking, S/N floor, resample, normalize)"),
        (ROOT / "tensor" / "build_tensor.py",
         "Stage 3: build wavelength-block tensor"),
        (ROOT / "methods" / "stage4_checkpoint.py",
         "Stage 4: compression methods checkpoint (100-star subset, verifies n_params)"),
        (ROOT / "experiments" / "run_comparison.py",
         "Stage 5: matched-budget sweep -- all 4 methods x 5 budgets (~30-45 min)"),
        (ROOT / "experiments" / "robustness_sn2.py",
         "Stage 5 robustness: S/N>=2.0 subset sweep"),
        (ROOT / "experiments" / "equivalent_width_check.py",
         "Stage 6: equivalent-width evaluation (Ca II K, Na D, H-alpha)"),
        (ROOT / "eval" / "plots.py",
         "Stage 7: generate all figures (Stages 1-4 in fig6 recompute Tucker; ~2-3 min)"),
    ]

    print("\nReproduction script: Tucker Decomposition vs. PCA for SDSS Stellar Spectra")
    print("Stages to run:", len(stages))
    wall_start = time.perf_counter()

    runtimes = []
    for script, desc in stages:
        runtimes.append((desc, run(script, desc)))

    total = time.perf_counter() - wall_start
    print(f"\n{'='*60}")
    print("  All stages complete")
    print(f"  Total wall time: {total/60:.1f} min")
    print(f"{'='*60}")
    for desc, t in runtimes:
        print(f"  {t:6.0f}s  {desc[:60]}")
    print(f"\nOutputs:")
    print(f"  results/sweep_results.csv        -- global error by method/budget")
    print(f"  results/per_subclass_results.csv -- per-subclass error breakdown")
    print(f"  results/equivalent_width_results.csv -- Stage 6 EW measurements")
    print(f"  eval/fig[1-8]_*.png              -- all paper figures")
    print(f"  report/summary.md                -- written summary (static, not regenerated)")


if __name__ == "__main__":
    main()
