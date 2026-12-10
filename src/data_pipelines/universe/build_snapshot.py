"""
This module builds the weekly production universe snapshot.

steps:
1. fetch iShares IWB holdings (membership)
2. fetch IB identities (conId, ISIN, exchange, stock type) + validation
3. Merge both, validate, save parquet `UNIVERSE_DIR/<as_of>.parquet`, plus adds / drops / renames versus the previous snapshot

The snapshot is a record: every holding is kept with its resolution status; the tradable universe is derived from it.
The IB connection is supplied by the caller; this module never opens one (as in the other two universe modules)
"""

import pandas as pd
from datetime import date
from pathlib import Path
import re
import logging

from ib_async import IB

from src.data_pipelines.universe.ishares_holdings import load_latest_holdings
from src.data_pipelines.universe.ib_identifiers import (fetch_contract_details,
                                                        validate_identifiers, identifiers_from_details)
from src.paths import UNIVERSE_DIR

logger = logging.getLogger(__name__)

SNAPSHOT_NAME_RE = re.compile(r"\d{4}-\d{2}-\d{2}")   # snapshot files are named <as_of>.parquet


# --- Pure logic ---
def merge_snapshot(holdings: pd.DataFrame, identifiers: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Left-join IB identifiers onto the holdings (every holding is kept) and attach the <as_of> date"""
    df = holdings.merge(identifiers, how="left", on="ticker", validate="one_to_one")
    df["as_of"] = as_of
    return df


def diff_snapshots(previous: pd.DataFrame, current: pd.DataFrame) -> dict[str, list]:
    """Adds, drops and renames between two snapshots; key on con_id; resolved rows only"""
    prev_res = previous[previous["status"] == "resolved"]
    cur_res = current[current["status"] == "resolved"]
    adds = cur_res.loc[~cur_res["con_id"].isin(prev_res["con_id"]), "ticker"].tolist()
    drops = prev_res.loc[~prev_res["con_id"].isin(cur_res["con_id"]), "ticker"].tolist()
    m = pd.merge(prev_res, cur_res, how="inner", on="con_id", validate="one_to_one")
    renames = m.loc[m["ticker_x"] != m["ticker_y"], ["ticker_x", "ticker_y"]]

    return {'adds': adds, 'drops': drops, 'renames': list(zip(renames["ticker_x"], renames["ticker_y"]))}


def validate_snapshot(snapshot: pd.DataFrame, as_of: date) -> None:
    """Failures: empty snapshot, holdings without status, wrong as_of (ValueError raised for each)"""
    if snapshot.empty:
        raise ValueError("Snapshot validation failed: empty snapshot")

    failures = []

    missing = snapshot.loc[snapshot["status"].isna(), "ticker"].tolist()
    if missing:
        failures.append(f"Missing status for tickers {missing}")

    if (snapshot["as_of"] != as_of).any():
        failures.append(f"as_of column has {sorted(set(snapshot['as_of']))}, expected {as_of}")

    if failures:
        raise ValueError("Snapshot validation failed:\n- " + "\n- ".join(failures))


# --- I/O ---

def find_previous_snapshot(universe_dir: Path, as_of: date) -> Path | None:
    """Latest <YYYY-MM-DD>.parquet in universe_dir dated strictly before as_of"""
    files = []
    for path in universe_dir.glob("*.parquet"):
        if SNAPSHOT_NAME_RE.fullmatch(path.stem) and date.fromisoformat(path.stem) < as_of:
            files.append(path)
    if not files:
        return None
    return max(files, key=lambda p: p.stem)


def build_snapshot(ib: IB, universe_dir: Path = UNIVERSE_DIR, today: date | None = None) -> tuple[Path, dict | None]:
    """
    Download holdings, resolve IB identities, validate, difference wrt previous snapshot, write parquet
    Every validation runs before anything is written: on failure the previous snapshot stays the latest
    Returns the snapshot path and the diff dictionary
    """
    as_of, holdings = load_latest_holdings(today)
    details = fetch_contract_details(ib, holdings["ticker"].tolist())
    identifiers = identifiers_from_details(details)
    validate_identifiers(identifiers)

    snapshot = merge_snapshot(holdings, identifiers, as_of)
    validate_snapshot(snapshot, as_of)

    previous_snapshot = find_previous_snapshot(universe_dir, as_of)
    if previous_snapshot is not None:
        diff = diff_snapshots(pd.read_parquet(previous_snapshot), snapshot)
        logger.info("Diff vs %s:", previous_snapshot.name)
        logger.info("%d added: %s", len(diff["adds"]), diff["adds"])
        logger.info("%d dropped: %s", len(diff["drops"]), diff["drops"])
        logger.info("%d renamed: %s", len(diff["renames"]), diff["renames"])
    else:
        diff = None
        logger.info("No previous snapshot, difference skipped")

    snapshot_path = universe_dir / f"{as_of}.parquet"
    universe_dir.mkdir(parents=True, exist_ok=True)
    snapshot.to_parquet(snapshot_path, index=False)
    logger.info("Snapshot written: %s (%d rows)", snapshot_path, len(snapshot))
    return snapshot_path, diff