"""
Single canonical entry point for regenerating every committed figure in
eval/. Root-cause fix for QA Issue #12 (a committed figure, fig_nad_r2_vs_
bias.png, silently went stale after its generator script was fixed -- the
fix landed in experiments/generate_degeneracy_analysis.py but the figure it
produces was never regenerated, because figure generation was split across
two scripts that could be run independently and drift apart).

There is now exactly one command that regenerates every figure in eval/:

    python eval/make_all_figures.py

It always regenerates everything -- there is no cached/partial mode, so
there is no way to fix one figure's generator without the others picking up
the same fix. Run this, and only this, before committing anything in eval/.

To check whether the committed figures are still current (without
overwriting them), use eval/verify_figures_current.py instead.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

import plots  # noqa: E402
import generate_degeneracy_analysis as gda  # noqa: E402


def main():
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

    gda.generate_main_degeneracy()
    gda.generate_robustness_degeneracy()
    gda.generate_fig_nad_bias_investigation()
    gda.generate_fig_nad_r2_vs_bias()

    print("\nAll figures + degeneracy-analysis CSVs regenerated.")


if __name__ == "__main__":
    main()
