"""
Fail-loudly check for QA Issue #12: are the committed eval/*.png figures
actually what the current code + current results/ CSVs would produce right
now, or has one silently gone stale?

Regenerates every figure into a scratch directory via make_all_figures.py
and pixel-diffs each one against the committed version in eval/. Does NOT
overwrite anything in eval/ or results/ -- read-only with respect to the
repo (it does write into the scratch directory, which is cleaned up after).

Usage:
    python eval/verify_figures_current.py

Exits 0 if every figure matches. Exits 1 and prints a table of mismatches
otherwise. Run this before committing anything that touches results/ CSVs
or eval/plots.py / experiments/generate_degeneracy_analysis.py.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

EVAL_DIR = Path(__file__).parent


def main():
    scratch = Path(tempfile.mkdtemp(prefix="fig_verify_"))
    sys.path.insert(0, str(EVAL_DIR))
    sys.path.insert(0, str(EVAL_DIR.parent / "experiments"))

    try:
        import plots
        import generate_degeneracy_analysis as gda

        plots.OUT_DIR = scratch
        gda.EVAL_DIR = scratch

        print(f"Regenerating all figures into scratch dir {scratch} ...\n")
        plots.figure1_main_sweep()
        plots.figure2_per_subclass_degenerate()
        plots.figure3_headline_gap()
        plots.figure4_signed_error_bias()
        plots.figure5_degenerate_constant_error()
        plots.figure6_k_sweep_compressibility()
        plots.figure7_mechanism2_scale_dependence()
        plots.figure8_contamination_before_after()
        plots.figure9_bootstrap_gap_cis()
        plots.figure10_mean_centering_causal()
        gda.generate_fig_nad_bias_investigation()
        gda.generate_fig_nad_r2_vs_bias()

        committed = sorted(EVAL_DIR.glob("*.png"))
        print(f"\n{'figure':45s} {'status'}")
        print("-" * 60)
        any_stale = False
        for path in committed:
            fresh_path = scratch / path.name
            if not fresh_path.exists():
                print(f"{path.name:45s} SKIPPED (no generator ran for this file)")
                continue
            old = np.array(Image.open(path).convert("RGB"))
            new = np.array(Image.open(fresh_path).convert("RGB"))
            if old.shape != new.shape:
                print(f"{path.name:45s} STALE (shape mismatch)")
                any_stale = True
                continue
            diff = np.abs(old.astype(int) - new.astype(int))
            if diff.max() == 0:
                print(f"{path.name:45s} current")
            else:
                pct = (diff.sum(axis=-1) > 0).mean() * 100
                print(f"{path.name:45s} STALE ({pct:.2f}% of pixels differ)")
                any_stale = True

        print()
        if any_stale:
            print("FAILED: at least one committed figure does not match what the "
                  "current code + data would produce. Run "
                  "`python eval/make_all_figures.py` and commit the result.")
        else:
            print("OK: every committed figure matches current code + data.")
        return 1 if any_stale else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
