"""
Test script for ib_identifiers.py module
"""
import logging

import pandas as pd
import numpy as np
import pytest

from src.data_pipelines.universe.ib_identifiers import (
    details_to_row, identifiers_from_details, validate_identifiers,
)

class FakeTagValue:
    def __init__(self, tag: str = "ISIN", value: str = "US000001"):
        self.tag = tag
        self.value = value


class FakeContract:
    def __init__(self, conId: int = 1, primaryExchange: str = "NYSE"):
        self.conId = conId
        self.primaryExchange = primaryExchange


class FakeContractDetails:
    def __init__(self, contract: FakeContract | None = None, secIdList: list[FakeTagValue] | None = None, stockType: str = "COMMON", longName: str = "TEST CORP"):
        self.contract = contract if contract is not None else FakeContract()
        self.secIdList = [FakeTagValue("CUSIP","00000"),*secIdList] if secIdList is not None else [FakeTagValue("CUSIP","00000"),FakeTagValue()]
        self.stockType = stockType
        self.longName = longName


def test_details_to_row_resolved():
    d = details_to_row("TTT",[FakeContractDetails()])
    assert d == {
        "ticker": "TTT",
        "status": "resolved",
        "con_id": 1,
        "primary_exchange": "NYSE",
        "isin": "US000001",
        "stock_type": "COMMON",
        "long_name": "TEST CORP",
    }

# Tests: details_to_row()
def test_unresolved():
    d = details_to_row("TTT",[])
    assert d == {
        "ticker": "TTT",
        "status": "unresolved",
        "con_id": None,
        "primary_exchange": None,
        "isin": None,
        "stock_type": None,
        "long_name": None,
    }

def test_ambiguous():
    d = details_to_row("TTT",[FakeContractDetails(),FakeContractDetails()])
    assert d == {
        "ticker": "TTT",
        "status": "ambiguous",
        "con_id": None,
        "primary_exchange": None,
        "isin": None,
        "stock_type": None,
        "long_name": None,
    }


def test_isin_not_first():
    d = details_to_row("TTT", [FakeContractDetails(secIdList=[FakeTagValue(value="US999")])])
    assert d["isin"] == "US999"


def test_ISIN_missing():
    d = details_to_row("TTT",[FakeContractDetails(secIdList=[])])
    assert d['isin'] is None
    assert d['status'] == 'resolved'


def test_same_keys_all_branch():
    d1 = details_to_row("TTT",[FakeContractDetails()])
    d2 = details_to_row("TTT",[])
    d3 = details_to_row("TTT",[FakeContractDetails(),FakeContractDetails()])
    key_list = ["ticker","status","con_id","primary_exchange","isin","stock_type","long_name"]
    assert list(d1.keys()) == list(d2.keys()) == list(d3.keys()) == key_list


def test_ticker_always_present():
    d1 = details_to_row("TTT",[FakeContractDetails()])
    d2 = details_to_row("TTT",[])
    d3 = details_to_row("TTT",[FakeContractDetails(),FakeContractDetails()])
    assert d1['ticker'] == 'TTT' and d2['ticker'] == 'TTT' and d3['ticker'] == 'TTT'


# Test: identifiers_from_details()
def test_one_row_per_ticker():
    details_tickers = {'TTT1':[FakeContractDetails()],
               'TTT2':[],
               'TTT3':[FakeContractDetails(),FakeContractDetails()],}
    df = identifiers_from_details(details_tickers)
    assert len(df) == 3 and set(df["ticker"].to_list()) == set(details_tickers.keys())


def test_unexpected_stock_type(caplog):
    details_tickers = {'TTT1':[FakeContractDetails(stockType="ADR")]}
    with caplog.at_level(logging.WARNING):
        identifiers_from_details(details_tickers)
    assert "unexpected stock type" in caplog.text
    assert "TTT1" in caplog.text


def test_unresolved_not_unexpected_type(caplog):
    details_tickers = {'TTT1':[]}
    with caplog.at_level(logging.WARNING):
        identifiers_from_details(details_tickers)
    assert "unexpected stock type" not in caplog.text


# Tests: validate_identifiers
def make_identifiers(n_resolved: int, n_unresolved: int = 0) -> pd.DataFrame:
    """Clean synthetic identifiers: unique tickers and con_ids for resolved rows, None fields for unresolved."""
    resolved = [{"ticker": f"R{i}", "status": "resolved", "con_id": i, "primary_exchange": "NYSE",
         "isin": f"US{i:010d}", "stock_type": "COMMON", "long_name": f"TEST CORP {i}"} for i in range(n_resolved)]
    unresolved = [{"ticker": f"U{i}", "status": "unresolved", "con_id": None, "primary_exchange": None,
         "isin": None, "stock_type": None, "long_name": None} for i in range(n_unresolved)]
    return pd.DataFrame(resolved + unresolved)


def test_clean_pass():
    validate_identifiers(make_identifiers(n_resolved=200, n_unresolved=0))


def test_boundary_pass():
    validate_identifiers(make_identifiers(n_resolved=198, n_unresolved=2))


def test_boundary_fail():
    with pytest.raises(ValueError, match="resolved share"):
        validate_identifiers(make_identifiers(n_resolved=197, n_unresolved=3))


def test_duplicate_con_id():
    df = make_identifiers(n_resolved=200)
    df.loc[1,'con_id'] = df.loc[0,'con_id']
    with pytest.raises(ValueError) as exc:
        validate_identifiers(df)
        msg = str(exc.value)
        assert "duplicated con_id" in msg
        assert "['R0', 'R1']" in msg


def test_unresolved_none_not_duplicates():
    validate_identifiers(make_identifiers(n_resolved=200, n_unresolved=2))


def test_empty():
    with pytest.raises(ValueError, match="no rows"):
        validate_identifiers(pd.DataFrame())


def test_all_failures():
    df = make_identifiers(n_resolved=200, n_unresolved=20)
    df.loc[1, 'con_id'] = df.loc[0, 'con_id']
    with pytest.raises(ValueError) as exc:
        validate_identifiers(df)
        msg = str(exc.value)
        assert "duplicated con_id" in msg
        assert "resolved share" in msg