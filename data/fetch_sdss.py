"""
Stage 1: Environment + Data Fetch

Queries SDSS DR17 for real stellar spectra (CLASS='STAR', SUBCLASS populated)
and downloads the real spectrum FITS files via astroquery's SDSS.get_spectra.
No synthetic/fabricated data is generated anywhere in this script.

Checkpoint: print subclass distribution. Flag any subclass with < 10 examples.
"""

import logging
from pathlib import Path

import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astroquery.sdss import SDSS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
DATA_DIR = Path(__file__).parent
CACHE_DIR = DATA_DIR / "fits_cache"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

QUERY_LIMIT = 3000
BATCH_SIZE = 25

SQL_QUERY_TEMPLATE = """
SELECT TOP {limit}
    plate, mjd, fiberID, class, subClass, snMedian, run2d
FROM SpecObj
WHERE class = 'STAR'
    AND subClass IS NOT NULL
    AND snMedian > 0
ORDER BY plate, mjd, fiberID
"""


def _decode(value):
    """SDSS SQL Server VARCHAR columns come back as bytes via astropy; decode to str."""
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    return value.strip() if isinstance(value, str) else value


def query_sdss_metadata() -> pd.DataFrame:
    """Query real SDSS DR17 metadata for stars with a populated subclass. Raises on failure."""
    query = SQL_QUERY_TEMPLATE.format(limit=QUERY_LIMIT)
    logger.info("Submitting SDSS SQL query to data release 17...")
    response = SDSS.query_sql_async(query, data_release=17, timeout=120)
    raw_text = response.text

    try:
        result = SDSS._parse_result(response)
    except Exception:
        logger.error("Failed to parse SDSS response. Raw response (first 20 lines):")
        for i, line in enumerate(raw_text.splitlines()[:20], start=1):
            logger.error(f"{i:02d}: {line}")
        raise

    if result is None or len(result) == 0:
        logger.error("Query returned no rows. Raw response (first 20 lines):")
        for i, line in enumerate(raw_text.splitlines()[:20], start=1):
            logger.error(f"{i:02d}: {line}")
        raise RuntimeError("SDSS query returned no results")

    logger.info(f"Query returned {len(result)} rows.")
    df = result.to_pandas()
    df["subClass"] = df["subClass"].apply(_decode)
    df["run2d"] = df["run2d"].apply(_decode)
    df["class"] = df["class"].apply(_decode)
    return df


def cache_path(plate: int, mjd: int, fiberid: int) -> Path:
    return CACHE_DIR / f"spec-{int(plate):04d}-{int(mjd):05d}-{int(fiberid):04d}.fits"


def _slim_hdulist(hdul: fits.HDUList) -> fits.HDUList:
    """Real SDSS spectrum files bundle dozens of per-exposure frame HDUs we don't
    need (~2MB/file). Keep only the primary header and the COADD table (flux,
    loglam, ivar, and_mask, or_mask, wdisp, sky, model) that Stage 2 needs."""
    primary = fits.PrimaryHDU(header=hdul[0].header)
    coadd = fits.BinTableHDU(data=hdul["COADD"].data, header=hdul["COADD"].header, name="COADD")
    return fits.HDUList([primary, coadd])


def _fetch_one(plate: int, mjd: int, fiberid: int) -> fits.HDUList:
    spectra = SDSS.get_spectra(plate=int(plate), mjd=int(mjd), fiberID=int(fiberid), data_release=17)
    if not spectra:
        raise RuntimeError(f"No spectrum returned for plate={plate} mjd={mjd} fiberID={fiberid}")
    return spectra[0]


def _is_valid_cache_file(p: Path) -> bool:
    """A write interrupted by e.g. a full disk leaves a truncated file that still
    exists on disk but isn't a readable FITS file. Verify, don't just check existence."""
    try:
        with fits.open(p) as hdul:
            _ = hdul["COADD"].data["loglam"]
        return True
    except Exception:
        return False


def download_batch(rows: pd.DataFrame) -> dict:
    """Download (or reuse cached) real spectra for a batch of metadata rows.
    Returns {row_index: local_path} for every row that has a verified local file."""
    paths = {}
    to_fetch = []
    for idx, row in rows.iterrows():
        p = cache_path(row.plate, row.mjd, row.fiberID)
        if p.exists() and _is_valid_cache_file(p):
            paths[idx] = p
        else:
            to_fetch.append(idx)

    if not to_fetch:
        return paths

    fetch_rows = rows.loc[to_fetch]
    match_table = Table.from_pandas(fetch_rows[["plate", "mjd", "fiberID", "run2d"]])

    try:
        spectra = SDSS.get_spectra(matches=match_table, data_release=17)
    except Exception as e:
        spectra = None
        logger.warning(f"Batch get_spectra failed ({e}); falling back to per-row fetch.")

    if spectra is not None and len(spectra) == len(fetch_rows):
        for idx, hdul in zip(to_fetch, spectra):
            row = rows.loc[idx]
            p = cache_path(row.plate, row.mjd, row.fiberID)
            _slim_hdulist(hdul).writeto(p, overwrite=True)
            paths[idx] = p
        return paths

    if spectra is not None:
        logger.warning(
            f"Batch returned {len(spectra)} spectra for {len(fetch_rows)} requested rows; "
            "falling back to per-row fetch to keep results correctly matched."
        )

    for idx in to_fetch:
        row = rows.loc[idx]
        try:
            hdul = _fetch_one(row.plate, row.mjd, row.fiberID)
            p = cache_path(row.plate, row.mjd, row.fiberID)
            _slim_hdulist(hdul).writeto(p, overwrite=True)
            paths[idx] = p
        except Exception as e:
            logger.warning(f"Failed to fetch plate={row.plate} mjd={row.mjd} fiberID={row.fiberID}: {e}")

    return paths


def build_manifest(metadata: pd.DataFrame) -> pd.DataFrame:
    """Download real spectra for every metadata row and build the manifest.
    Rows whose spectrum could not be fetched are dropped and logged, never faked."""
    logger.info("Downloading real spectra and building manifest...")

    manifest_rows = []
    n = len(metadata)

    for start in range(0, n, BATCH_SIZE):
        batch = metadata.iloc[start:start + BATCH_SIZE]
        paths = download_batch(batch)

        for idx, row in batch.iterrows():
            if idx not in paths:
                continue
            manifest_rows.append({
                "plate": int(row.plate),
                "mjd": int(row.mjd),
                "fiberID": int(row.fiberID),
                "subclass": row.subClass,
                "sn_median": float(row.snMedian),
                # relative to the repo root, not an absolute machine-specific
                # path -- so the manifest is portable across clones
                "local_fits_path": str(paths[idx].relative_to(ROOT)),
            })

        done = min(start + BATCH_SIZE, n)
        logger.info(f"  Processed {done}/{n} ({len(manifest_rows)} cached so far)")

    failed = n - len(manifest_rows)
    if failed:
        logger.warning(f"{failed}/{n} rows could not be fetched and were dropped from the manifest.")

    return pd.DataFrame(manifest_rows)


def ensure_cached(manifest: pd.DataFrame) -> None:
    """For every row in an ALREADY-BUILT manifest, verify its FITS file is
    present and valid on this machine; fetch any that are missing.

    This is what makes a fresh clone with the committed manifest.csv but an
    empty fits_cache/ actually work: previously, Stage 1 treated manifest
    existence as "data is ready" and skipped downloading entirely (QA Issue
    1), so a fresh clone would load the manifest, print the checkpoint, and
    then crash in Stage 2 with FileNotFoundError. Now Stage 1 always
    verifies every row's file, regardless of whether the manifest itself
    was just built or was already on disk.

    Uses per-row fetch (_fetch_one), not the batch path (download_batch's
    match_table needs a `run2d` column that the committed manifest schema
    doesn't carry) -- slower per-file but correct, and the common case
    (files already cached and valid) costs only a cheap FITS-open check per
    row, no network call.
    """
    missing = []
    for _, row in manifest.iterrows():
        p = cache_path(row.plate, row.mjd, row.fiberID)
        if not (p.exists() and _is_valid_cache_file(p)):
            missing.append(row)

    if not missing:
        logger.info(f"All {len(manifest)} manifest FITS files already cached and valid.")
        return

    logger.info(
        f"{len(missing)}/{len(manifest)} manifest rows are missing a valid cached "
        f"FITS file. Fetching..."
    )
    failed = []
    for i, row in enumerate(missing, start=1):
        p = cache_path(row.plate, row.mjd, row.fiberID)
        try:
            hdul = _fetch_one(row.plate, row.mjd, row.fiberID)
            _slim_hdulist(hdul).writeto(p, overwrite=True)
        except Exception as e:
            logger.warning(f"Failed to fetch plate={row.plate} mjd={row.mjd} fiberID={row.fiberID}: {e}")
            failed.append(row)
        if i % 25 == 0 or i == len(missing):
            logger.info(f"  Fetched {i}/{len(missing)}")

    if failed:
        logger.warning(
            f"{len(failed)}/{len(missing)} rows could not be fetched even after retry. "
            "These stars will be missing from data/fits_cache/ and Stage 2 will fail "
            "trying to load them -- either re-run Stage 1 (transient network issue) or "
            "remove these rows from data/manifest.csv."
        )


def print_subclass_checkpoint(manifest: pd.DataFrame) -> None:
    """Checkpoint: print subclass distribution. Flag any subclass with < 10 examples."""
    logger.info("\n" + "=" * 70)
    logger.info("CHECKPOINT: Subclass Distribution")
    logger.info("=" * 70)

    subclass_counts = manifest["subclass"].value_counts().sort_values(ascending=False)

    print("\nSubclass Counts:")
    print("-" * 40)
    for subclass, count in subclass_counts.items():
        flag = " [WARNING: <10 examples]" if count < 10 else ""
        print(f"  {subclass:20s}: {count:4d}{flag}")

    print("-" * 40)
    print(f"Total spectra: {len(manifest)}")
    print(f"Unique subclasses: {len(subclass_counts)}")

    low_count_subclasses = subclass_counts[subclass_counts < 10]
    if len(low_count_subclasses) > 0:
        print(f"\nWARNING: {len(low_count_subclasses)} subclass(es) have < 10 examples:")
        for subclass, count in low_count_subclasses.items():
            print(f"    {subclass}: {count}")
        print("\nThese will be included but flagged as high-variance in downstream analysis.")
    else:
        print("\nAll subclasses have >= 10 examples.")

    logger.info("=" * 70 + "\n")


def main():
    """Main Stage 1 pipeline."""
    logger.info("Starting Stage 1: Environment + Data Fetch")

    if MANIFEST_PATH.exists():
        logger.info(f"Manifest already exists at {MANIFEST_PATH}. Loading...")
        manifest = pd.read_csv(MANIFEST_PATH)
        logger.info(f"Loaded {len(manifest)} spectra from existing manifest.")
    else:
        metadata = query_sdss_metadata()
        manifest = build_manifest(metadata)
        manifest.to_csv(MANIFEST_PATH, index=False)
        logger.info(f"Manifest saved to {MANIFEST_PATH}")

    # Always verify/download, whether the manifest was just built or was
    # already on disk -- this is what makes a fresh clone (committed
    # manifest.csv, empty fits_cache/) actually fetch the data (QA Issue 1).
    ensure_cached(manifest)

    print_subclass_checkpoint(manifest)

    logger.info("Stage 1 complete. Proceeding to Stage 2 (no manual confirmation gate -- review the checkpoint output above if running stages individually).")


if __name__ == "__main__":
    main()
