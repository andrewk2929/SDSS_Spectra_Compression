"""
Stage 3: Tensor construction

Splits the shared wavelength grid into physically meaningful blocks (named
absorption-feature windows plus continuum-only blocks filling the rest) and
reshapes the (n_stars, n_wavelength) flux matrix into a 3-way tensor
(n_stars, block_width, n_blocks).

Checkpoint: saves a plot of one spectrum with block boundaries overlaid to
tensor/checkpoint_stage3_blocks.png for visual confirmation that feature
blocks actually land on the intended absorption lines.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
TENSOR_DIR = Path(__file__).parent
INPUT_PATH = DATA_DIR / "processed_spectra.npz"
TENSOR_PATH = TENSOR_DIR / "spectral_tensor.npz"
BLOCK_MAP_PATH = TENSOR_DIR / "block_map.csv"
CHECKPOINT_PLOT_PATH = TENSOR_DIR / "checkpoint_stage3_blocks.png"

BLOCK_WIDTH = 100  # pixels (~100 A; this grid runs at ~1.0 A/pixel)

# Named absorption features to give their own block: (label, center wavelength in A)
FEATURES = [
    ("CaII_K_H", (3933.66 + 3968.47) / 2),
    ("Hbeta", 4861.35),
    ("NaD", (5889.95 + 5895.92) / 2),
    ("Halpha", 6562.79),
]


def feature_windows(wavelength: np.ndarray) -> list:
    """Pixel-index (label, start, end) for each named feature: BLOCK_WIDTH
    pixels wide, centered on the feature wavelength, clipped to the grid."""
    n = len(wavelength)
    windows = []
    for label, center_wl in FEATURES:
        center_idx = int(np.argmin(np.abs(wavelength - center_wl)))
        start = max(0, center_idx - BLOCK_WIDTH // 2)
        end = min(n, start + BLOCK_WIDTH)
        start = end - BLOCK_WIDTH  # re-anchor to keep exactly BLOCK_WIDTH pixels if clipped
        windows.append((label, start, end))
    return windows


def continuum_windows(wavelength: np.ndarray, claimed: list) -> list:
    """Fill every pixel range not claimed by a feature window with
    BLOCK_WIDTH-pixel continuum blocks, blue to red. A leftover run of pixels
    shorter than BLOCK_WIDTH at a gap boundary is truncated (dropped), not
    padded, so every block is built only from real, non-duplicated pixels."""
    n = len(wavelength)
    claimed_mask = np.zeros(n, dtype=bool)
    for _, start, end in claimed:
        claimed_mask[start:end] = True

    windows = []
    i = 0
    block_num = 0
    while i < n:
        if claimed_mask[i]:
            i += 1
            continue
        run_start = i
        while i < n and not claimed_mask[i]:
            i += 1
        run_end = i

        for block_start in range(run_start, run_end - BLOCK_WIDTH + 1, BLOCK_WIDTH):
            windows.append((f"continuum_{block_num}", block_start, block_start + BLOCK_WIDTH))
            block_num += 1

        dropped = (run_end - run_start) % BLOCK_WIDTH
        if dropped:
            logger.info(
                f"  Dropped {dropped} leftover pixels in gap "
                f"[{wavelength[run_start]:.1f}, {wavelength[run_end - 1]:.1f}] A (shorter than one block)"
            )
    return windows


def build_blocks(wavelength: np.ndarray) -> list:
    feature_blocks = feature_windows(wavelength)
    cont_blocks = continuum_windows(wavelength, feature_blocks)
    all_blocks = feature_blocks + cont_blocks
    all_blocks.sort(key=lambda b: b[1])
    return all_blocks


def save_checkpoint_plot(wavelength, flux, blocks):
    rng = np.random.default_rng(0)
    idx = int(rng.integers(0, flux.shape[0]))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(wavelength, flux[idx], linewidth=0.7, color="black")
    colors = plt.cm.tab20(np.linspace(0, 1, len(blocks)))
    ylim_top = ax.get_ylim()[1]
    for (label, start, end), color in zip(blocks, colors):
        ax.axvspan(wavelength[start], wavelength[end - 1], color=color, alpha=0.25)
        if not label.startswith("continuum"):
            center_wl = wavelength[(start + end) // 2]
            ax.axvline(center_wl, color="red", linestyle="--", linewidth=0.8)
            ax.text(center_wl, ylim_top * 0.95, label, rotation=90, fontsize=8, ha="center", va="top")

    ax.set_xlabel("Wavelength (A)")
    ax.set_ylabel("Normalized flux")
    ax.set_title("Stage 3 checkpoint: block boundaries over one spectrum")
    fig.tight_layout()
    fig.savefig(CHECKPOINT_PLOT_PATH, dpi=150)
    plt.close(fig)
    logger.info(f"Checkpoint plot saved to {CHECKPOINT_PLOT_PATH}")


def main():
    logger.info("Starting Stage 3: Tensor construction")

    data = np.load(INPUT_PATH)
    flux = data["flux"]
    wavelength = data["wavelength"]
    subclass = data["subclass"]

    blocks = build_blocks(wavelength)
    n_blocks = len(blocks)
    n_stars = flux.shape[0]
    logger.info(f"{n_blocks} blocks of width {BLOCK_WIDTH} pixels covering the {len(wavelength)}-pixel grid")

    tensor = np.empty((n_stars, BLOCK_WIDTH, n_blocks), dtype=np.float64)
    block_rows = []
    for b, (label, start, end) in enumerate(blocks):
        tensor[:, :, b] = flux[:, start:end]
        block_rows.append({
            "block_index": b, "label": label,
            "wl_start": wavelength[start], "wl_end": wavelength[end - 1],
            "pixel_start": start, "pixel_end": end,
        })

    if np.isnan(tensor).any():
        raise RuntimeError("NaNs present in tensor -- stopping, not papering over it")

    np.savez(
        TENSOR_PATH,
        tensor=tensor,
        subclass=subclass,
        block_labels=np.array([row["label"] for row in block_rows]),
    )
    pd.DataFrame(block_rows).to_csv(BLOCK_MAP_PATH, index=False)

    logger.info(f"Tensor shape: {tensor.shape} (n_stars, block_width, n_blocks)")
    logger.info(f"Saved tensor to {TENSOR_PATH}, block map to {BLOCK_MAP_PATH}")
    print("\nBlock map:")
    print(pd.DataFrame(block_rows).to_string(index=False))

    save_checkpoint_plot(wavelength, flux, blocks)

    logger.info("Stage 3 complete. Proceeding to Stage 4 (no manual confirmation gate -- review the checkpoint output above if running stages individually).")


if __name__ == "__main__":
    main()
