"""
Tests for src/data_pipelines/universe/build_snapshot.py (minimal DataFrames, no IB, no network).
"""
from datetime import date

import pandas as pd
import pytest
from pandas.errors import MergeError

from src.data_pipelines.universe.build_snapshot import (
    diff_snapshots, find_previous_snapshot, merge_snapshot, validate_snapshot,
)

AS_OF = date(2026, 12, 4)


def snap(rows: list[tuple]) -> pd.DataFrame:
    """Minimal snapshot from (ticker, status, con_id) tuples."""
    return pd.DataFrame(rows, columns=["ticker", "status", "con_id"])


previous = snap([("AAA", "resolved", 1), ("BK", "resolved", 2), ("OLD", "resolved", 3)])
current = snap([("AAA", "resolved", 1), ("BNY", "resolved", 2), ("NEW", "resolved", 4)])
holdings = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "name": ["A co", "B co", "C co"]})
identifiers = snap([("AAA", "resolved", 1), ("BBB", "resolved", 2)])   # CCC deliberately missing


# --- Tests: merge_snapshot ---

def test_holding_without_identifier_kept():
    m = merge_snapshot(holdings, identifiers, AS_OF)
    ccc = m.loc[m["ticker"] == "CCC"]
    assert len(m) == 3
    assert ccc["status"].isna().all()
    assert ccc["name"].item() == "C co"


def test_as_of_column():
    m = merge_snapshot(holdings, identifiers, AS_OF)
    assert (m["as_of"] == AS_OF).all()


def test_duplicate_ticker_raises():
    dup = pd.concat([holdings, holdings.iloc[[0]]], ignore_index=True)
    with pytest.raises(MergeError):
        merge_snapshot(dup, identifiers, AS_OF)


# --- Tests: diff_snapshots ---

def test_add_drop_rename():
    assert diff_snapshots(previous, current) == {
        "adds": ["NEW"], "drops": ["OLD"], "renames": [("BK", "BNY")],
    }


def test_unresolved_rows_ignored():
    unresolved = snap([("U1", "unresolved", None), ("U2", "unresolved", None)])
    prev_u = pd.concat([previous, unresolved], ignore_index=True)
    cur_u = pd.concat([current, unresolved], ignore_index=True)
    assert diff_snapshots(prev_u, cur_u) == diff_snapshots(previous, current)


def test_identical_snapshots():
    assert diff_snapshots(previous, previous) == {"adds": [], "drops": [], "renames": []}


# --- Tests: validate_snapshot ---

def test_clean_pass():
    validate_snapshot(current.assign(as_of=AS_OF), AS_OF)


def test_empty():
    with pytest.raises(ValueError, match="empty snapshot"):
        validate_snapshot(pd.DataFrame(), AS_OF)


def test_missing_status_names_ticker():
    bad = pd.concat([current, snap([("BB1", None, None)])], ignore_index=True).assign(as_of=AS_OF)
    with pytest.raises(ValueError, match=r"Missing status for tickers \['BB1'\]"):
        validate_snapshot(bad, AS_OF)


def test_wrong_as_of():
    with pytest.raises(ValueError, match="as_of column has"):
        validate_snapshot(current.assign(as_of=AS_OF), date(2026, 12, 5))


# --- Tests: find_previous_snapshot ---

def test_find_previous_snapshot(tmp_path):
    for name in ["2026-11-20", "2026-12-04", "2026-12-11", "notes"]:
        (tmp_path / f"{name}.parquet").touch()
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "2026-12-10.parquet").touch()

    assert find_previous_snapshot(tmp_path, date(2026, 12, 11)) == tmp_path / "2026-12-04.parquet"
    assert find_previous_snapshot(tmp_path, date(2026, 12, 4)) == tmp_path / "2026-11-20.parquet"
    assert find_previous_snapshot(tmp_path, date(2026, 11, 20)) is None
    assert find_previous_snapshot(tmp_path, date(2026, 12, 25)) == tmp_path / "2026-12-11.parquet"