"""
Stage 7: final figures for report/summary.md.

All figures are built entirely from already-logged results -- no
reconstructions are recomputed. Sources:
  - results/sweep_results.csv (global error vs. budget, n_stars=2220)
  - results/per_subclass_results.csv (per-subclass error, n_stars=2220)
  - results/degenerate_subclass_analysis.csv (which subclasses are
    degenerate on the wavelength/block axes, at each Stage 5 budget --
    the corrected "common" group excludes these, see FINDINGS.md Section 2)
  - results/equivalent_width_results.csv (per-star EW measurements)

IMPORTANT (2026-06-28 correction): degenerate (flat-line) subclasses score
*deceptively well* on relative Frobenius error (a metric artifact -- see
FINDINGS.md Section 2), not badly. So the figures below do NOT frame
degenerate subclasses as "why tucker_adaptive looks bad" -- the opposite is
true. Figure 3 (the gap plot) is the actual headline figure: it shows the
real, corrected pattern (tucker_adaptive's rare-vs-common gap stays flat
and negative; the other 3 methods' gap widens positively with budget).

Figure 1: global error vs. budget per method, annotated with the fraction
of the dataset sitting behind a degenerate tucker_adaptive reconstruction
at each budget -- so a reader can see that tucker_adaptive's competitive
standing here is partly explained by a metric blind spot, not pure
compression quality.

Figure 2: per-subclass error at the headline (~340k) budget, colored by
degenerate/non-degenerate status -- visually, degenerate (red) bars are
*lower*, not higher, demonstrating the metric artifact directly.

Figure 3 (headline): rare-vs-non-degenerate-common error gap vs. budget,
all 4 methods -- the corrected central result of this project.

Figure 4: Mechanism 2 -- signed equivalent-width error distributions,
showing tucker_adaptive's one-sided amplitude-underestimation bias.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

RESULTS_DIR = Path(__file__).parent.parent / "results"
OUT_DIR = Path(__file__).parent

METHOD_COLORS = {
    "pca": "#1f77b4",
    "tucker_global": "#ff7f0e",
    "tucker_adaptive": "#2ca02c",
    "block_independent": "#d62728",
}
METHOD_LABELS = {
    "pca": "PCA",
    "tucker_global": "Tucker (global)",
    "tucker_adaptive": "Tucker (adaptive)",
    "block_independent": "Block-independent",
}

HEADLINE_BUDGET = 368674  # ~340k target, energy_threshold=0.97 for tucker_adaptive


def figure1_main_sweep():
    sweep = pd.read_csv(RESULTS_DIR / "sweep_results.csv")
    sweep = sweep[sweep["n_stars"] == 2220]
    degen = pd.read_csv(RESULTS_DIR / "degenerate_subclass_analysis.csv")
    degen_pct = (
        degen[degen["is_degenerate_wavelength_block"]]
        .groupby("n_params_budget")["n_stars_in_subclass"].sum() / 2220 * 100
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    for method in ["pca", "tucker_global", "tucker_adaptive", "block_independent"]:
        rows = sweep[sweep["method"] == method].sort_values("n_params_stored")
        ax.plot(
            rows["n_params_stored"], rows["relative_frobenius_error"],
            marker="o", color=METHOD_COLORS[method], label=METHOD_LABELS[method], linewidth=1.8,
        )
        if method == "tucker_adaptive":
            for _, r in rows.iterrows():
                pct = degen_pct.get(r["n_params_stored"], 0)
                ax.annotate(
                    f"{pct:.0f}% degenerate\n(scores well anyway)",
                    (r["n_params_stored"], r["relative_frobenius_error"]),
                    textcoords="offset points", xytext=(8, 10), fontsize=7, color="#2ca02c",
                )

    ax.set_xlabel("Total stored parameters")
    ax.set_ylabel("Relative Frobenius error")
    ax.set_title(
        "Global compression error vs. parameter budget\n"
        "(% labels: fraction of dataset behind a degenerate tucker_adaptive reconstruction --\n"
        "these score deceptively well on this metric despite carrying no real spectral structure)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_main_sweep.png", dpi=150)
    plt.close(fig)
    print("Saved fig1_main_sweep.png")


def figure2_per_subclass_degenerate():
    sub = pd.read_csv(RESULTS_DIR / "per_subclass_results.csv")
    degen = pd.read_csv(RESULTS_DIR / "degenerate_subclass_analysis.csv")
    degen_here = degen[degen["n_params_budget"] == HEADLINE_BUDGET].set_index("subclass")
    # results/ CSVs are append-only (QA Issue 2 -- unresolved, tracked for
    # Phase 3): re-running Stage 5/6b on top of an already-committed
    # sweep_results.csv appends a second, value-identical copy of the
    # current-era rows rather than replacing them, which regenerates
    # degenerate_subclass_analysis.csv with duplicate (budget, subclass)
    # rows. Deduplicating here (values are identical across duplicates,
    # confirmed -- this is row multiplication, not row disagreement) is a
    # narrow fix for the resulting crash, not a fix for the root cause.
    degen_here = degen_here[~degen_here.index.duplicated(keep="first")]

    ta = sub[(sub["method"] == "tucker_adaptive") & (sub["n_params_stored"] == HEADLINE_BUDGET)].copy()
    ta = ta.drop_duplicates(subset=["subclass"], keep="first")
    ta["is_degenerate"] = ta["subclass"].map(degen_here["is_degenerate_wavelength_block"])
    ta = ta.sort_values("n_spectra_in_subclass", ascending=False)

    rare_mean = ta.loc[ta["n_spectra_in_subclass"] < 20, "relative_frobenius_error_subclass"].mean()
    non_deg_common_mean = ta.loc[
        (ta["n_spectra_in_subclass"] >= 20) & (~ta["is_degenerate"]), "relative_frobenius_error_subclass"
    ].mean()

    fig, ax = plt.subplots(figsize=(16, 6))
    colors = ["#d62728" if d else "#1f77b4" for d in ta["is_degenerate"]]
    ax.bar(range(len(ta)), ta["relative_frobenius_error_subclass"], color=colors)
    ax.axhline(rare_mean, color="black", linestyle="--", linewidth=1.2)
    ax.axhline(non_deg_common_mean, color="gray", linestyle=":", linewidth=1.2)
    ax.text(len(ta) - 1, rare_mean, f" rare mean={rare_mean:.3f}", fontsize=8, va="bottom", ha="right")
    ax.text(len(ta) - 1, non_deg_common_mean, f" non-deg common mean={non_deg_common_mean:.3f}",
            fontsize=8, va="top", ha="right")
    ax.set_xticks(range(len(ta)))
    ax.set_xticklabels(
        [f"{r.subclass}\n(n={r.n_spectra_in_subclass})" for r in ta.itertuples()],
        rotation=90, fontsize=6.5,
    )
    ax.set_ylabel("Relative Frobenius error (tucker_adaptive)")
    ax.set_title(
        "tucker_adaptive per-subclass error at the ~340k headline budget, sorted by population size\n"
        "red = degenerate (flat-line) -- note red bars tend LOWER, not higher: this metric scores\n"
        "degenerate reconstructions deceptively well (see FINDINGS.md Section 2), it is not a quality signal"
    )
    ax.legend(handles=[
        Patch(color="#1f77b4", label="non-degenerate"),
        Patch(color="#d62728", label="degenerate (flat-line, scores deceptively well)"),
    ])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_per_subclass_degenerate.png", dpi=150)
    plt.close(fig)
    print("Saved fig2_per_subclass_degenerate.png")


def _corrected_gap_table(sweep_path, sub_path, degen_path):
    sweep = pd.read_csv(RESULTS_DIR / sweep_path)
    sub = pd.read_csv(RESULTS_DIR / sub_path)
    degen = pd.read_csv(RESULTS_DIR / degen_path)
    if "n_stars" in sweep.columns:
        sweep = sweep[sweep["n_stars"] == 2220]
    ta_budgets = sorted(degen["n_params_budget"].unique())

    rows = []
    for method in ["pca", "tucker_global", "tucker_adaptive", "block_independent"]:
        m_rows = sweep[sweep["method"] == method].sort_values("n_params_stored")
        for _, r in m_rows.iterrows():
            p = r["n_params_stored"]
            nearest = min(ta_budgets, key=lambda b: abs(b - p))
            d = degen[degen["n_params_budget"] == nearest]
            large = d[d["n_stars_in_subclass"] >= 20]
            non_deg_large = large.loc[~large["is_degenerate_wavelength_block"], "subclass"].tolist()

            s = sub[(sub["method"] == method) & (sub["n_params_stored"] == p)]
            common_err = s.loc[s["subclass"].isin(non_deg_large), "relative_frobenius_error_subclass"].mean()
            rare_err = s.loc[s["n_spectra_in_subclass"] < 20, "relative_frobenius_error_subclass"].mean()
            rows.append({"method": method, "n_params": p, "gap": rare_err - common_err})
    return pd.DataFrame(rows)


def figure3_headline_gap():
    gap_df = _corrected_gap_table(
        "sweep_results.csv", "per_subclass_results.csv", "degenerate_subclass_analysis.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    for method in ["pca", "tucker_global", "tucker_adaptive", "block_independent"]:
        rows = gap_df[gap_df["method"] == method].sort_values("n_params")
        ax.plot(rows["n_params"], rows["gap"], marker="o", linewidth=2.2,
                color=METHOD_COLORS[method], label=METHOD_LABELS[method])
    ax.axhline(0, color="black", linewidth=1, linestyle="-")
    ax.set_xlabel("Total stored parameters")
    ax.set_ylabel("Rare-subclass error minus non-degenerate-common error")
    ax.set_title(
        "Headline result: rare-vs-common error gap, corrected common-group definition\n"
        "(common = non-degenerate, n>=20 subclasses, re-derived per budget)\n"
        "tucker_adaptive stays negative and flat; the other 3 methods widen positively with budget"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_headline_gap.png", dpi=150)
    plt.close(fig)
    print("Saved fig3_headline_gap.png")


def figure4_signed_error_bias():
    df = pd.read_csv(RESULTS_DIR / "equivalent_width_results.csv")
    degen = pd.read_csv(RESULTS_DIR / "degenerate_subclass_analysis.csv")
    degenerate_subclasses = set(
        degen.loc[
            (degen["n_params_budget"] == HEADLINE_BUDGET) & (degen["is_degenerate_wavelength_block"]),
            "subclass",
        ]
    )
    df["is_degenerate"] = df["subclass"].isin(degenerate_subclasses)
    df["signed_error"] = df["ew_reconstructed"] - df["ew_original"]
    non_deg = df[~df["is_degenerate"]]

    lines = ["CaII_K", "NaD", "Halpha"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    for ax, line in zip(axes, lines):
        sub = non_deg[non_deg["line_name"] == line]
        for method in ["pca", "tucker_global", "tucker_adaptive", "block_independent"]:
            vals = sub[sub["method"] == method]["signed_error"]
            vals = vals[vals.abs() < vals.quantile(0.98)]  # trim extreme tail for display only
            ax.hist(vals, bins=40, histtype="step", density=True, linewidth=1.8,
                     color=METHOD_COLORS[method], label=METHOD_LABELS[method])
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(line)
        ax.set_xlabel("Signed EW error (reconstructed - original), A")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Mechanism 2: tucker_adaptive's signed equivalent-width error is one-sided (underestimates depth);\n"
        "the other 3 methods are centered on zero. Non-degenerate subclasses only (Mechanism 1 excluded)."
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_signed_error_bias.png", dpi=150)
    plt.close(fig)
    print("Saved fig4_signed_error_bias.png")


def figure5_degenerate_constant_error():
    """Standing-rule audit: Mechanism 1's core claim ('degenerate subclasses
    have constant, budget-invariant error -- because the reconstruction
    literally doesn't change once degenerate') was stated from a table only.
    Plot error vs. budget directly for degenerate vs. non-degenerate
    subclasses to confirm visually."""
    sweep = pd.read_csv(RESULTS_DIR / "sweep_results.csv")
    clean_params = sorted(sweep[(sweep["n_stars"] == 2220) & (sweep["method"] == "tucker_adaptive")]["n_params_stored"])
    sub = pd.read_csv(RESULTS_DIR / "per_subclass_results.csv")
    ta = sub[(sub["method"] == "tucker_adaptive") & (sub["n_params_stored"].isin(clean_params))]

    degenerate_subclasses = ["F9", "F5", "K1", "A0", "G2", "K7"]
    non_degenerate_subclasses = ["M5", "K3", "K5"]
    present = set(ta["subclass"])
    for group_name, group in [("degenerate", degenerate_subclasses), ("non-degenerate", non_degenerate_subclasses)]:
        missing = [sc for sc in group if sc not in present]
        if missing:
            print(f"  WARNING fig5: {group_name} subclass(es) {missing} not present in this dataset -- "
                  f"skipped, not plotted. This figure was written for specific subclasses observed "
                  f"in the 2220-star dataset and will need a different set on another dataset.")
    degenerate_subclasses = [sc for sc in degenerate_subclasses if sc in present]
    non_degenerate_subclasses = [sc for sc in non_degenerate_subclasses if sc in present]

    fig, ax = plt.subplots(figsize=(9, 6))
    for sc in degenerate_subclasses:
        rows = ta[ta["subclass"] == sc].sort_values("n_params_stored")
        ax.plot(rows["n_params_stored"], rows["relative_frobenius_error_subclass"],
                marker="o", linestyle="--", color="#d62728", alpha=0.7, linewidth=1.3)
    for sc in non_degenerate_subclasses:
        rows = ta[ta["subclass"] == sc].sort_values("n_params_stored")
        ax.plot(rows["n_params_stored"], rows["relative_frobenius_error_subclass"],
                marker="s", linestyle="-", color="#1f77b4", alpha=0.85, linewidth=1.8)

    ax.plot([], [], marker="o", linestyle="--", color="#d62728", label="degenerate (F9,F5,K1,A0,G2,K7)")
    ax.plot([], [], marker="s", linestyle="-", color="#1f77b4", label="non-degenerate (M5,K3,K5)")
    ax.set_xlabel("Total stored parameters")
    ax.set_ylabel("Relative Frobenius error (tucker_adaptive)")
    ax.set_title(
        "Audit check: degenerate subclasses' error is flat across budget (reconstruction\n"
        "doesn't change once degenerate) and LOWER than non-degenerate subclasses' declining error"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_degenerate_constant_error.png", dpi=150)
    plt.close(fig)
    print("Saved fig5_degenerate_constant_error.png")


def figure6_k_sweep_compressibility():
    """Standing-rule audit: the star-axis-insulation k-sweep claim ('F9/F5
    are MORE wavelength-compressible than every rare subclass tested') was
    stated from a table only. Recompute (not previously saved to a CSV) and
    plot directly."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "methods"))
    import tensorly as tl
    from tensorly.decomposition import tucker

    data = np.load(RESULTS_DIR.parent / "data" / "processed_spectra.npz")
    tensor = np.load(RESULTS_DIR.parent / "tensor" / "spectral_tensor.npz")["tensor"]
    subclass = data["subclass"]

    common = ["F9", "F5", "K3", "M5"]
    rare = ["A9", "F6", "A1", "B5", "A5"]
    k_list = [1, 2, 3, 5, 8, 12, 16, 20]

    present = set(np.unique(subclass))
    missing = [sc for sc in common + rare if sc not in present]
    if missing:
        print(f"  WARNING fig6: subclass(es) {missing} not present in this dataset -- "
              f"skipped (would otherwise crash tensorly on an empty sub-tensor). This "
              f"figure was written for specific subclasses observed in the 2220-star "
              f"dataset and will need a different set on another dataset.")
    common = [sc for sc in common if sc in present]
    rare = [sc for sc in rare if sc in present]

    rows = []
    for sc in common + rare:
        idx = np.flatnonzero(subclass == sc)
        sub_tensor = tensor[idx]
        n_s = len(idx)
        for k in k_list:
            r1 = n_s
            r2 = min(k, sub_tensor.shape[1])
            r3 = min(k, sub_tensor.shape[2])
            core, factors = tucker(sub_tensor, rank=[r1, r2, r3], init="svd")
            recon = tl.tucker_to_tensor((core, factors))
            rel_frob = np.linalg.norm(sub_tensor - recon) / np.linalg.norm(sub_tensor)
            rows.append({"subclass": sc, "group": "common" if sc in common else "rare", "n_stars": n_s, "k": k, "rel_frob": rel_frob})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "star_axis_k_sweep.csv", index=False)
    print(f"Saved results/star_axis_k_sweep.csv ({len(df)} rows)")

    fig, ax = plt.subplots(figsize=(9, 6))
    for sc in common:
        rows_sc = df[df["subclass"] == sc].sort_values("k")
        ax.plot(rows_sc["k"], rows_sc["rel_frob"], marker="o", linestyle="-", color="#1f77b4", linewidth=1.8)
    for sc in rare:
        rows_sc = df[df["subclass"] == sc].sort_values("k")
        ax.plot(rows_sc["k"], rows_sc["rel_frob"], marker="^", linestyle="--", color="#d62728", linewidth=1.3, alpha=0.8)
    ax.plot([], [], marker="o", linestyle="-", color="#1f77b4", label="common (F9,F5,K3,M5)")
    ax.plot([], [], marker="^", linestyle="--", color="#d62728", label="rare (A9,F6,A1,B5,A5)")
    ax.set_xlabel("Wavelength/block rank k (star-axis forced exact for everyone)")
    ax.set_ylabel("Relative Frobenius error")
    ax.set_title(
        "Audit check: with the star-axis confound removed, are common subclasses\n"
        "really harder to compress in the wavelength dimension than rare ones?"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_k_sweep_compressibility.png", dpi=150)
    plt.close(fig)
    print("Saved fig6_k_sweep_compressibility.png")


def figure7_mechanism2_scale_dependence():
    """SUPERSEDED AUDIT FIGURE (kept for the audit trail, not as current
    evidence). Originally built to check the claim 'absolute bias is roughly
    constant across lines; H-alpha just has the smallest true EW scale'.
    That claim was explicitly RETRACTED on 2026-07-03 (FINDINGS.md/summary.md
    Section 5): the per-subclass analysis showed Na D and H-alpha biases are
    driven by two different mechanisms (wavelength-mode rank vs. intrinsic
    line depth) that happen to average out to similar numbers in this
    dataset, not one shared "constant absolute bite". The bars below still
    show real, correct numbers (mean signed bias, % line strength
    recovered) -- only the "roughly constant / explains" framing in the
    original titles was wrong, so the titles here now say so explicitly
    instead of re-asserting it. See eval/fig_nad_r2_vs_bias.png for the
    current, corrected mechanism figure."""
    degenerate_subclasses = {"F9", "F5", "K1", "A0", "G2", "K7", "A8", "O8"}
    df = pd.read_csv(RESULTS_DIR / "equivalent_width_results.csv")
    df["is_degenerate"] = df["subclass"].isin(degenerate_subclasses)
    df["signed_error"] = df["ew_reconstructed"] - df["ew_original"]
    ta = df[(df["method"] == "tucker_adaptive") & (~df["is_degenerate"])]

    lines = ["CaII_K", "NaD", "Halpha"]
    bias = [ta[ta["line_name"] == ln]["signed_error"].mean() for ln in lines]
    true_ew = [ta[ta["line_name"] == ln]["ew_original"].mean() for ln in lines]
    recovered_pct = [(true_ew[i] + bias[i]) / true_ew[i] * 100 for i in range(3)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].bar(lines, [abs(b) for b in bias], color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[0].set_ylabel("|mean signed EW bias| (A)")
    axes[0].set_title("Absolute bias: similar across lines BY COINCIDENCE\n(not one shared mechanism -- see retraction below)")
    for i, b in enumerate(bias):
        axes[0].text(i, abs(b) + 0.02, f"{b:+.2f}A", ha="center", fontsize=9)

    axes[1].bar(lines, recovered_pct, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[1].axhline(100, color="black", linestyle=":", linewidth=1)
    axes[1].set_ylabel("% of true line strength recovered")
    axes[1].set_title("Relative impact: scales with how small the true EW is")
    for i, p in enumerate(recovered_pct):
        axes[1].text(i, p + 2, f"{p:.0f}%", ha="center", fontsize=9)
        axes[1].text(i, 5, f"true EW={true_ew[i]:.2f}A", ha="center", fontsize=8, color="white")

    fig.suptitle(
        "SUPERSEDED (2026-07-03): the 'roughly constant absolute bias' reading of this chart was retracted.\n"
        "Na D and H-alpha biases have two separate causes (rank vs. intrinsic depth) -- see FINDINGS.md Section 5\n"
        "and eval/fig_nad_r2_vs_bias.png for the corrected account. Numbers below are still accurate."
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig7_mechanism2_scale_dependence.png", dpi=150)
    plt.close(fig)
    print("Saved fig7_mechanism2_scale_dependence.png")


def figure8_contamination_before_after():
    """Standing-rule audit: Section 6 / FINDINGS.md Section 3's contamination
    claims ('PCA dominance' and 'block_independent fails rare worst' did not
    hold up) were stated from before/after tables only. Plot directly."""
    sweepB = pd.read_csv(RESULTS_DIR / "sweep_results_BEFORE_contamination_fix.csv")
    sweepA = pd.read_csv(RESULTS_DIR / "sweep_results.csv")
    subB = pd.read_csv(RESULTS_DIR / "per_subclass_results_BEFORE_contamination_fix.csv")
    subA = pd.read_csv(RESULTS_DIR / "per_subclass_results.csv")
    common = ["F9", "M5", "F5", "K3"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    pca_b = sweepB[(sweepB["n_stars"] == 2306) & (sweepB["method"] == "pca")].sort_values("n_params_stored")
    pca_a = sweepA[(sweepA["n_stars"] == 2220) & (sweepA["method"] == "pca")].sort_values("n_params_stored")
    tg_a = sweepA[(sweepA["n_stars"] == 2220) & (sweepA["method"] == "tucker_global")].sort_values("n_params_stored")
    axes[0].plot(pca_b["n_params_stored"], pca_b["relative_frobenius_error"], marker="o", label="pca BEFORE (contaminated)", color="#1f77b4")
    axes[0].plot(pca_a["n_params_stored"], pca_a["relative_frobenius_error"], marker="o", label="pca AFTER (clean)", color="#1f77b4", linestyle="--")
    axes[0].plot(tg_a["n_params_stored"], tg_a["relative_frobenius_error"], marker="s", label="tucker_global AFTER (clean)", color="#ff7f0e", linestyle="--")
    axes[0].set_xlabel("Total stored parameters")
    axes[0].set_ylabel("Relative Frobenius error")
    axes[0].set_title("PCA 'dominance' before vs. after contamination fix")
    axes[0].legend(fontsize=8)

    def gap_series(sweep, sub, n_stars, method):
        rows = sweep[(sweep["n_stars"] == n_stars) & (sweep["method"] == method)].sort_values("n_params_stored")
        out = []
        for _, r in rows.iterrows():
            s = sub[(sub["method"] == method) & (sub["n_params_stored"] == r["n_params_stored"])]
            c = s.loc[s["subclass"].isin(common), "relative_frobenius_error_subclass"].mean()
            rr = s.loc[s["n_spectra_in_subclass"] < 20, "relative_frobenius_error_subclass"].mean()
            out.append((r["n_params_stored"], rr - c))
        return out

    bi_before = gap_series(sweepB, subB, 2306, "block_independent")
    bi_after = gap_series(sweepA, subA, 2220, "block_independent")
    axes[1].plot(*zip(*bi_before), marker="o", label="block_independent BEFORE", color="#d62728")
    axes[1].plot(*zip(*bi_after), marker="o", label="block_independent AFTER", color="#d62728", linestyle="--")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Total stored parameters")
    axes[1].set_ylabel("Rare-minus-common gap (original F9/M5/F5/K3 definition)")
    axes[1].set_title("block_independent's rare-class gap before vs. after fix")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig8_contamination_before_after.png", dpi=150)
    plt.close(fig)
    print("Saved fig8_contamination_before_after.png")


def figure9_bootstrap_gap_cis():
    """Pre-publication verification, Task 1: subclass-level bootstrap 95% CIs
    on the headline rare-minus-common gap (Section 2 / summary.md Section 3).
    Plotted, not just tabulated, per the standing rule: this determines
    whether the headline gap is distinguishable from zero, which changes how
    the claim must be read."""
    df = pd.read_csv(RESULTS_DIR / "bootstrap_gap_cis.csv")
    methods = ["pca", "tucker_global", "tucker_adaptive", "block_independent"]
    # small x-offset per method so error bars at the same budget don't overlap
    offsets = {"pca": -900, "tucker_global": -300, "tucker_adaptive": 300, "block_independent": 900}

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for method in methods:
        rows = df[df["method"] == method].sort_values("n_params")
        x = rows["n_params"] + offsets[method]
        y = rows["observed_gap"]
        yerr = np.vstack([y - rows["ci_b_lo"], rows["ci_b_hi"] - y])
        ax.errorbar(
            x, y, yerr=yerr, marker="o", linestyle="-", linewidth=1.6, capsize=4,
            color=METHOD_COLORS[method], label=METHOD_LABELS[method],
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Total stored parameters")
    ax.set_ylabel("Rare-minus-common gap (95% CI, subclass-level bootstrap, n=1000)")
    ax.set_title(
        "Bootstrap 95% CIs on the headline gap: only tucker_adaptive's gap is\n"
        "distinguishable from zero at most budgets -- the other 3 methods' gaps are not\n"
        "(subclass-level resampling; see summary.md Section 3 / FINDINGS.md Section 2 for caveats)"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_bootstrap_gap_cis.png", dpi=150)
    plt.close(fig)
    print("Saved fig9_bootstrap_gap_cis.png")


def figure10_mean_centering_causal():
    """Pre-publication verification, Task 2: mean-centering control experiment,
    the causal test of Mechanism 1. Plots per-subclass wavelength-mode rank
    (r2) for the 6 focus subclasses, uncentered vs. centered, at both tested
    budgets -- the direct visual of the claim 'centering eliminates the
    degenerate rank-1 collapse' (required by the standing rule: no causal
    claim without a plot)."""
    df = pd.read_csv(RESULTS_DIR / "task2_focus_subclass_ranks.csv")
    focus = ["F9", "F5", "K1", "A0", "G2", "K7"]
    budgets = ["~85k", "~340k"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    x = np.arange(len(focus))
    width = 0.35
    for ax, budget in zip(axes, budgets):
        b = df[df["budget"] == budget]
        r2_unc = [b[(b["subclass"] == sc) & (b["centering"] == "uncentered")]["r2"].values[0] for sc in focus]
        r2_cen = [b[(b["subclass"] == sc) & (b["centering"] == "centered")]["r2"].values[0] for sc in focus]
        ax.bar(x - width / 2, r2_unc, width, color="#d62728", label="uncentered (degenerate: r2=1)")
        ax.bar(x + width / 2, r2_cen, width, color="#1f77b4", label="centered (non-degenerate)")
        ax.axhline(1, color="black", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(focus)
        ax.set_title(f"Budget {budget}")
        ax.set_xlabel("Focus subclass (originally degenerate, uncentered)")
    axes[0].set_ylabel("Wavelength-mode rank (r2)")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Mean-centering control experiment: causal test of Mechanism 1\n"
        "All 6 focus subclasses are degenerate (r2=1) uncentered, at both budgets; ALL 6 become\n"
        "non-degenerate once per-subclass mean-centering is applied (6/6 -> 0/6, both budgets)"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig10_mean_centering_causal.png", dpi=150)
    plt.close(fig)
    print("Saved fig10_mean_centering_causal.png")


if __name__ == "__main__":
    figure1_main_sweep()
    figure2_per_subclass_degenerate()
    figure3_headline_gap()
    figure4_signed_error_bias()
    figure5_degenerate_constant_error()
    figure6_k_sweep_compressibility()
    figure7_mechanism2_scale_dependence()
    figure8_contamination_before_after()
    figure9_bootstrap_gap_cis()
    figure10_mean_centering_causal()
