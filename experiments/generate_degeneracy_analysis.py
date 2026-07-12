"""
Generates the degeneracy-analysis CSVs and the two NaD-investigation figures
that are referenced throughout the paper but previously had no committed
generator code (QA Issue 3).

Outputs (all overwritten on each run):
  results/degenerate_subclass_analysis.csv
      Per-subclass HOSVD rank tuple + degeneracy flag at each of the five
      tucker_adaptive headline budget thresholds (main dataset, n_stars=2220).

  results/degenerate_subclass_analysis_robustness_sn2.csv
      Same, but for the S/N>=2.0 robustness-check subset (n_stars=1945).

  eval/fig_nad_bias_investigation.png
      Two-panel figure: signed NaD EW bias vs S/N per star (left),
      and per-subclass mean bias vs mean S/N scatter (right).
      Demonstrates the subclass-composition artifact that explains the
      apparent S/N-dependence of NaD bias (FINDINGS.md Section 5,
      RESEARCH_LOG.md 2026-07-03 entry).

  eval/fig_nad_r2_vs_bias.png
      Per-subclass wavelength-mode rank (r2) vs mean signed EW bias for
      NaD (r=0.521) and Hα (r≈0.2, dominated by EW_orig not r2).

Run from the repo root:
    python experiments/generate_degeneracy_analysis.py

Requirements: processed_spectra.npz and spectral_tensor.npz must already
exist (run Stages 2 and 3 first). The NaD figures also require
results/equivalent_width_results.csv (run Stage 6 first).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "methods"))
sys.path.insert(0, str(ROOT / "tensor"))

from tucker_adaptive import _hosvd_energy_rank  # noqa: E402
import tensorly as tl                             # noqa: E402

RESULTS_DIR = ROOT / "results"
EVAL_DIR    = ROOT / "eval"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_degeneracy(tensor: np.ndarray, subclass: np.ndarray,
                        thresholds_budgets: list[tuple[float, int]]) -> pd.DataFrame:
    """For each (threshold, n_params_budget) pair, compute per-subclass
    ranks (r1, r2, r3) and the degeneracy flag (r2<=1 or r3<=1)."""
    rows = []
    for thr, budget in thresholds_budgets:
        for sc in np.unique(subclass):
            idx = np.flatnonzero(subclass == sc)
            sub = tensor[idx]
            ranks = tuple(_hosvd_energy_rank(sub, mode, thr) for mode in range(3))
            degen = bool(ranks[1] <= 1 or ranks[2] <= 1)
            rows.append({
                "energy_threshold":             thr,
                "n_params_budget":              budget,
                "subclass":                     sc,
                "n_stars_in_subclass":          len(idx),
                "r1":                           ranks[0],
                "r2":                           ranks[1],
                "r3":                           ranks[2],
                "is_degenerate_wavelength_block": degen,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main-dataset degeneracy CSV
# ---------------------------------------------------------------------------

def generate_main_degeneracy() -> None:
    print("Loading main dataset (n_stars=2220)...")
    tensor   = np.load(ROOT / "tensor" / "spectral_tensor.npz")["tensor"]
    subclass = np.load(ROOT / "data"   / "processed_spectra.npz")["subclass"]
    assert tensor.shape[0] == len(subclass), (
        f"tensor ({tensor.shape[0]}) and processed_spectra ({len(subclass)}) "
        "row counts differ — re-run Stages 2 and 3 from the same manifest."
    )

    sweep = pd.read_csv(RESULTS_DIR / "sweep_results.csv")
    ta = (sweep[(sweep.n_stars == len(subclass)) & (sweep.method == "tucker_adaptive")]
          .sort_values("n_params_stored"))
    thresholds_budgets = list(zip(
        ta["energy_threshold"].astype(float),
        ta["n_params_stored"].astype(int),
    ))
    print(f"  Tucker-adaptive budgets: {[b for _, b in thresholds_budgets]}")

    df = _compute_degeneracy(tensor, subclass, thresholds_budgets)
    out = RESULTS_DIR / "degenerate_subclass_analysis.csv"
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} rows to {out.name}")

    # Summary
    for _, budget in thresholds_budgets:
        sub = df[df.n_params_budget == budget]
        n_degen = sub.is_degenerate_wavelength_block.sum()
        n_stars = sub[sub.is_degenerate_wavelength_block]["n_stars_in_subclass"].sum()
        print(f"  budget={budget:>8}: {n_degen:2d}/{len(sub)} subclasses degenerate "
              f"({n_stars}/{len(subclass)} stars, "
              f"{n_stars/len(subclass)*100:.1f}%)")


# ---------------------------------------------------------------------------
# S/N>=2.0 robustness degeneracy CSV
# ---------------------------------------------------------------------------

def generate_robustness_degeneracy() -> None:
    print("\nLoading S/N>=2.0 robustness subset...")
    processed = np.load(ROOT / "data" / "processed_spectra.npz")
    sn       = processed["sn_median"]
    subclass = processed["subclass"]
    flux     = processed["flux"]
    wl       = processed["wavelength"]

    mask = sn >= 2.0
    flux_sn2     = flux[mask]
    subclass_sn2 = subclass[mask]
    print(f"  {mask.sum()}/{len(sn)} stars with S/N>=2.0")

    # Rebuild tensor in memory (same block logic as build_tensor.py)
    from build_tensor import build_blocks, BLOCK_WIDTH  # noqa: E402
    blocks = build_blocks(wl)
    n_blocks = len(blocks)
    tensor_sn2 = np.empty((flux_sn2.shape[0], BLOCK_WIDTH, n_blocks))
    for b, (_, start, end) in enumerate(blocks):
        tensor_sn2[:, :, b] = flux_sn2[:, start:end]

    sweep = pd.read_csv(RESULTS_DIR / "sweep_results_robustness_sn2.csv")
    ta = sweep[sweep.method == "tucker_adaptive"].sort_values("n_params_stored")

    def _parse_threshold(rank_config: str) -> float:
        # rank_config is e.g. "energy=0.97"
        return float(rank_config.split("=")[1])

    thresholds_budgets = list(zip(
        ta["rank_config"].apply(_parse_threshold),
        ta["n_params_stored"].astype(int),
    ))
    print(f"  Robustness budgets: {[b for _, b in thresholds_budgets]}")

    df = _compute_degeneracy(tensor_sn2, subclass_sn2, thresholds_budgets)
    out = RESULTS_DIR / "degenerate_subclass_analysis_robustness_sn2.csv"
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} rows to {out.name}")


# ---------------------------------------------------------------------------
# NaD bias investigation figure
# ---------------------------------------------------------------------------

def generate_fig_nad_bias_investigation() -> None:
    ew_path = RESULTS_DIR / "equivalent_width_results.csv"
    degen_path = RESULTS_DIR / "degenerate_subclass_analysis.csv"
    if not ew_path.exists():
        print(f"\n  Skipping fig_nad_bias_investigation.png — {ew_path.name} not found "
              f"(run Stage 6 first).")
        return
    print("\nGenerating fig_nad_bias_investigation.png...")

    df    = pd.read_csv(ew_path)
    degen = pd.read_csv(degen_path)
    processed = np.load(ROOT / "data" / "processed_spectra.npz")

    # Degeneracy at the headline ~340k budget
    HEADLINE_BUDGET = 368674
    degen_here  = degen[degen.n_params_budget == HEADLINE_BUDGET]
    degen_subs  = set(degen_here[degen_here.is_degenerate_wavelength_block]["subclass"])
    df["sn"]    = processed["sn_median"][df.star_index.values]
    df["signed"] = df.ew_reconstructed - df.ew_original
    df["is_degen"] = df.subclass.isin(degen_subs)

    nad_ta = df[
        (df.line_name == "NaD") &
        (df.method == "tucker_adaptive") &
        (~df.is_degen)
    ].copy()

    KEY_SUBS = ["K3", "M5", "K5", "M4", "M6", "F0", "F2"]
    colors   = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: signed bias vs S/N per star, colour by subclass
    ax = axes[0]
    ax.axhline(0, color="black", lw=1)
    other = nad_ta[~nad_ta.subclass.isin(KEY_SUBS)]
    ax.scatter(other.sn, other.signed, s=5, c="gray", alpha=0.25, label="other")
    for i, sc in enumerate(KEY_SUBS):
        sub = nad_ta[nad_ta.subclass == sc]
        if len(sub) == 0:
            continue
        ax.scatter(sub.sn, sub.signed, s=15, c=[colors[i]], alpha=0.6, label=sc)
    ax.set_xlabel("S/N")
    ax.set_ylabel("Signed NaD EW error (recon − orig, Å)")
    ax.set_title("NaD signed bias vs S/N (tucker_adaptive,\nnon-degenerate subclasses)")
    ax.set_ylim(-20, 15)
    ax.legend(fontsize=7, ncol=2)

    # Right: per-subclass mean bias vs mean S/N, sized by n
    ax2 = axes[1]
    stats = nad_ta.groupby("subclass").agg(
        n=("signed", "count"),
        mean_signed=("signed", "mean"),
        mean_sn=("sn", "mean"),
    ).reset_index()
    stats = stats[stats.n >= 5]
    is_k3 = stats.subclass == "K3"
    is_m5 = stats.subclass == "M5"
    rest  = ~is_k3 & ~is_m5
    ax2.scatter(stats[rest].mean_sn, stats[rest].mean_signed,
                s=stats[rest].n * 0.7, c="steelblue", alpha=0.6)
    ax2.scatter(stats[is_k3].mean_sn, stats[is_k3].mean_signed,
                s=200, c="red",    marker="*", label="K3", zorder=5)
    ax2.scatter(stats[is_m5].mean_sn, stats[is_m5].mean_signed,
                s=200, c="orange", marker="*", label="M5", zorder=5)
    for _, r in stats.iterrows():
        ax2.annotate(r.subclass, (r.mean_sn, r.mean_signed), fontsize=6,
                     ha="center", va="bottom")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xlabel("Mean S/N")
    ax2.set_ylabel("Mean NaD signed bias (Å)")
    ax2.set_title("Per-subclass: mean bias vs mean S/N\n(bubble size = n stars)")
    ax2.legend()

    fig.tight_layout()
    out = EVAL_DIR / "fig_nad_bias_investigation.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  Saved {out.name}")


# ---------------------------------------------------------------------------
# NaD r2-vs-bias figure
# ---------------------------------------------------------------------------

def generate_fig_nad_r2_vs_bias() -> None:
    ew_path    = RESULTS_DIR / "equivalent_width_results.csv"
    degen_path = RESULTS_DIR / "degenerate_subclass_analysis.csv"
    if not ew_path.exists():
        print(f"\n  Skipping fig_nad_r2_vs_bias.png — {ew_path.name} not found.")
        return
    print("\nGenerating fig_nad_r2_vs_bias.png...")

    df    = pd.read_csv(ew_path)
    degen = pd.read_csv(degen_path)
    processed = np.load(ROOT / "data" / "processed_spectra.npz")
    tensor    = np.load(ROOT / "tensor" / "spectral_tensor.npz")["tensor"]
    subclass  = processed["subclass"]

    HEADLINE_BUDGET = 368674
    HEADLINE_THR    = 0.97
    degen_here = degen[degen.n_params_budget == HEADLINE_BUDGET]
    degen_subs = set(degen_here[degen_here.is_degenerate_wavelength_block]["subclass"])

    df["signed"]  = df.ew_reconstructed - df.ew_original
    df["is_degen"] = df.subclass.isin(degen_subs)
    ta = df[(df.method == "tucker_adaptive") & (~df.is_degen)]
    nad_bias = ta[ta.line_name == "NaD"].groupby("subclass")["signed"].mean()
    ha_bias  = ta[ta.line_name == "Halpha"].groupby("subclass")["signed"].mean()

    # Compute r2 (wavelength-mode rank) and per-line EW_orig per subclass.
    # nad_ew_orig colours the NaD panel; ha_ew_orig colours the Hα panel.
    rows = []
    for sc in np.unique(subclass):
        if sc in degen_subs:
            continue
        idx = np.flatnonzero(subclass == sc)
        if len(idx) < 8:
            # Match FINDINGS.md Section 5 stated methodology: n>=8.
            # This yields 24 subclasses and r=0.521, consistent with the reported value.
            # Using n>=5 (26 subclasses) gives r=0.535 — a pre-existing discrepancy
            # traced and resolved: the FINDINGS.md number is correct, the script was wrong.
            continue
        sub_tensor = tensor[idx]
        r2 = _hosvd_energy_rank(sub_tensor, 1, HEADLINE_THR)   # mode 1 = wavelength
        r3 = _hosvd_energy_rank(sub_tensor, 2, HEADLINE_THR)

        def _mean_ew(line: str) -> float:
            sub = ta[(ta.line_name == line) & (ta.subclass == sc)]
            return float(sub["ew_original"].mean()) if len(sub) > 0 else np.nan

        rows.append({
            "subclass":    sc,
            "n":           len(idx),
            "r2":          r2,
            "r3":          r3,
            "nad_bias":    nad_bias.get(sc, np.nan),
            "ha_bias":     ha_bias.get(sc, np.nan),
            "nad_ew_orig": _mean_ew("NaD"),
            "ha_ew_orig":  _mean_ew("Halpha"),
        })
    t = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (y_col, color_col, line_label) in zip(axes, [
        ("nad_bias", "nad_ew_orig", "NaD"),   # NaD panel: colour by NaD true EW
        ("ha_bias",  "ha_ew_orig",  "Hα"),    # Hα panel:  colour by Hα true EW
    ]):
        t2 = t.dropna(subset=[y_col, color_col])
        sc2 = ax.scatter(
            t2.r2, t2[y_col],
            s=t2.n * 0.8,
            c=t2[color_col],          # use the line-specific EW column
            cmap="RdYlBu",
            alpha=0.85,
        )
        fig.colorbar(sc2, ax=ax, label="mean EW_orig (Å)")
        for _, r in t2.iterrows():
            ax.annotate(r.subclass, (r.r2, r[y_col]), fontsize=7,
                        ha="center", va="bottom")
        ax.axhline(0, color="black", lw=1)
        r_val = t2.r2.corr(t2[y_col])
        ax.set_xlabel(f"Wavelength-mode rank r2 at budget ~340k (thr={HEADLINE_THR})")
        ax.set_ylabel("Mean signed EW bias (recon − orig, Å)")
        ax.set_title(f"{line_label}  (r[r2,bias]={r_val:.3f})")

    fig.suptitle(
        "tucker_adaptive: per-subclass wavelength rank vs EW bias\n"
        "(bubble size = n stars; colour = mean true EW)"
    )
    fig.tight_layout()
    out = EVAL_DIR / "fig_nad_r2_vs_bias.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  Saved {out.name}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    warnings.filterwarnings("ignore")
    RESULTS_DIR.mkdir(exist_ok=True)
    EVAL_DIR.mkdir(exist_ok=True)

    generate_main_degeneracy()
    generate_robustness_degeneracy()
    generate_fig_nad_bias_investigation()
    generate_fig_nad_r2_vs_bias()
    print("\nDone.")


if __name__ == "__main__":
    main()
