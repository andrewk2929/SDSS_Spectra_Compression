"""
Shared utilities for all compression methods: accuracy metrics and run
logging to results/sweep_results.csv, per performance-tracking-spec.md
section 1 (per-run metadata) and section 2 (accuracy metrics).
"""

import csv
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"
SWEEP_RESULTS_PATH = RESULTS_DIR / "sweep_results.csv"

RESULTS_DIR.mkdir(exist_ok=True)


@dataclass
class RunRecord:
    method: str
    timestamp: str
    n_stars: int
    rank_config: str
    n_params_stored: int
    init_method: str
    runtime_seconds: float
    rmse_global: float
    relative_frobenius_error: float
    snr_db: float
    dataset_version: str = ""
    energy_threshold: str = ""
    block_boundaries: str = ""
    random_seed: str = "deterministic"


def clear_previous_run(path: Path, dataset_version: str, version_column: str = "dataset_version") -> None:
    """Delete any existing rows tagged with this exact dataset_version before
    a fresh run appends its own rows for that version.

    Root-cause fix for QA Issue 2 (results CSVs are append-only, so
    re-running a stage on top of an already-populated file blindly appends
    a second copy of the same era's rows rather than replacing them --
    this is what broke figure2_per_subclass_degenerate and
    task1_bootstrap.py's reproducibility, see results/RESEARCH_LOG.md,
    2026-07-13 entry). Scoped to ONE dataset_version at a time, not a blanket
    truncate: other eras' rows (the Stage 4 checkpoint subset, the
    pre-contamination-fix comparison data) are deliberately kept for
    historical/comparison purposes and must not be deleted by a re-run of
    an unrelated stage.
    """
    if not path.exists():
        return
    df = pd.read_csv(path)
    if version_column not in df.columns or dataset_version not in set(df[version_column]):
        return
    df = df[df[version_column] != dataset_version]
    df.to_csv(path, index=False)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    diff = original - reconstructed
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    frob_orig = float(np.linalg.norm(original))
    frob_diff = float(np.linalg.norm(diff))
    rel_frob = frob_diff / frob_orig
    snr_db = 10.0 * np.log10((frob_orig ** 2) / (frob_diff ** 2)) if frob_diff > 0 else float("inf")
    return {"rmse_global": rmse, "relative_frobenius_error": rel_frob, "snr_db": snr_db}


def log_run(record: RunRecord) -> None:
    row = asdict(record)
    write_header = not SWEEP_RESULTS_PATH.exists()
    with open(SWEEP_RESULTS_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
