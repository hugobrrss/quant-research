"""
Resolve iShares IWB tickers to their IB identity (conId, ISIN, primary exchange, stock type)
Same layout as ishares_holdings module
The IB connection is supplied, this module never opens one
"""

import logging

import pandas as pd
from ib_async import IB, Stock

logger = logging.getLogger(__name__)

IDENTITY_FIELDS = ["con_id", "primary_exchange", "isin", "stock_type", "long_name"]
EXPECTED_STOCK_TYPES = {"COMMON", "REIT"}
MIN_RESOLVED_SHARE = 0.99


# --- I/O: the only function touching IB ---

def fetch_contract_details(ib: IB, tickers: list[str]) -> dict[str, list]:
    """Request contract details for each ticker; keep every result, including empty lists."""
    return {t: ib.reqContractDetails(Stock(t, "SMART", "USD")) for t in tickers}


# --- Pure logic ---

def details_to_row(ticker: str, details: list) -> dict:
    """
    Translate reqContractDetails into a proper Df row
    Every identity field to None if status is not resolved (exactly 1 match)
    """
    n_matches = len(details)
    if n_matches != 1:
        status = "unresolved" if n_matches == 0 else "ambiguous"
        return {"ticker": ticker, "status": status, **dict.fromkeys(IDENTITY_FIELDS)}

    d = details[0]
    return {
        "ticker": ticker,
        "status": "resolved",
        "con_id": d.contract.conId,
        "primary_exchange": d.contract.primaryExchange,
        "isin": next((tv.value for tv in d.secIdList if tv.tag == "ISIN"), None),
        "stock_type": d.stockType,
        "long_name": d.longName,
    }


def identifiers_from_details(details_by_ticker: dict[str, list]) -> pd.DataFrame:
    """
    Build the df with one row per ticker
    log unresolved, ambiguous and unexpected stock types
    """
    df = pd.DataFrame([details_to_row(t, d) for t, d in details_by_ticker.items()])

    resolved = df[df["status"] == "resolved"]
    unexpected = resolved.loc[~resolved["stock_type"].isin(EXPECTED_STOCK_TYPES), "ticker"].tolist()
    unresolved = df.loc[df["status"] == "unresolved", "ticker"].tolist()
    ambiguous = df.loc[df["status"] == "ambiguous", "ticker"].tolist()

    if unexpected:
        logger.warning("%d tickers with unexpected stock type: %s", len(unexpected), unexpected)
    if unresolved:
        logger.warning("%d tickers unresolved: %s", len(unresolved), unresolved)
    if ambiguous:
        logger.warning("%d tickers ambiguous: %s", len(ambiguous), ambiguous)

    return df


def validate_identifiers(df: pd.DataFrame) -> None:
    """
    Checks for empty input, resolved share below minimum, duplicated con_id
    Raise ValueError listing every failed check
    """
    if df.empty:
        raise ValueError("Identifiers validation failed: no rows")

    failures = []
    share = (df["status"] == "resolved").mean()
    if share < MIN_RESOLVED_SHARE:
        failures.append(f"resolved share {share:.1%} below {MIN_RESOLVED_SHARE:.0%}")

    resolved = df[df["status"] == "resolved"]
    duplicated = resolved.loc[resolved["con_id"].duplicated(keep=False), "ticker"].tolist()
    if duplicated:
        failures.append(f"duplicated con_id for tickers {duplicated}")

    if failures:
        raise ValueError("Identifiers validation failed:\n- " + "\n- ".join(failures))