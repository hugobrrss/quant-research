"""
CRSP module

Main variables (to be completed)
Column	Description
PERMNO	Permanent unique identifier assigned to a security by CRSP.
date	Trading date.
SHRCD	Share code identifying the type of security (e.g. common stock).
EXCHCD	Exchange code identifying the listing exchange (NYSE, AMEX, Nasdaq, etc.).
SICCD	Standard Industrial Classification (SIC) industry code.
TICKER	Stock ticker symbol.
COMNAM	Company name.
PRC	    Closing price of the security (always positive - absolute value taken on original variable).
VOL	    Daily trading volume (in shares, in hundreds for standard CRSP stock files).
RET	    Daily regular stock return (decimal format).
DLRET	Delisting return (decimal format).
SHROUT	Number of shares outstanding (in thousands).
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_crsp(path: Path) -> pd.DataFrame:
    """Loads CRSP data from file, sort, drops rows with missing price and computes total return"""
    df_crsp = pd.read_parquet(path)
    df_crsp = df_crsp.sort_values(by=["PERMNO", "date"])
    logger.info("%d rows dropped because of NaN price", df_crsp["PRC"].isna().sum())
    df_crsp = df_crsp.dropna(subset="PRC").reset_index(drop=True)
    df_crsp["ret_total"] = ((1 + df_crsp["RET"].fillna(0)) *
                            (1 + df_crsp["DLRET"].fillna(0)) - 1)
    df_crsp.loc[df_crsp["RET"].isna() & df_crsp["DLRET"].isna(), "ret_total"] = np.nan
    df_crsp["m_cap"] = df_crsp["PRC"] * df_crsp["SHROUT"]
    return df_crsp


def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Transform daily to monthly"""
    df = df.assign(month=df["date"].dt.to_period("M"), gross=1 + df["ret_total"])
    grouped = df.groupby(["PERMNO", "month"], sort=False)

    df_monthly = grouped.agg(
        TICKER=("TICKER", "last"),
        PRC=("PRC", "last"),
        SHROUT=("SHROUT", "last"),
        EXCHCD=("EXCHCD", "last"),
        SHRCD=("SHRCD", "last"),
        COMNAM=("COMNAM", "last"),
        SICCD=("SICCD", "last"),
        m_cap=("m_cap", "last"),
    )
    df_monthly["ret_total"] = grouped["gross"].prod(min_count=1) - 1
    df_monthly = df_monthly.reset_index()
    return df_monthly


def add_momentum(df: pd.DataFrame, k: int, p: int) -> pd.DataFrame:
    """Adds momentum to the dataframe: from $t-k$ to $t-p$, p>k"""
    if not 1 <= k < p: raise ValueError(f"Invalid momentum parameters")
    # create fully balanced panel first
    months = pd.period_range(df["month"].min(), df["month"].max(), freq="M")
    grid = pd.MultiIndex.from_product([df["PERMNO"].unique(), months], names=["PERMNO", "month"])
    full = df.assign(observed=True).set_index(["PERMNO", "month"]).reindex(grid).reset_index()

    grouped = (1 + full["ret_total"]).groupby(full["PERMNO"])

    compounded = 1.0
    for lag in range(k, p + 1):
        compounded = compounded * grouped.shift(lag)

    full[f"mom_{k}_{p}"] = compounded - 1
    full["m_cap_lag"] = full.groupby("PERMNO")["m_cap"].shift(1)
    full["EXCHCD_lag"] = full.groupby("PERMNO")["EXCHCD"].shift(1)

    return full[full["observed"].notna()].drop(columns="observed").reset_index(drop=True)


def assign_umd_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Creates the 2x3 sorts underlying the UMD portfolio"""
    df = df[df["mom_2_12"].notna() & (df["m_cap_lag"] > 0)]
    breakpoints = (df[df["EXCHCD_lag"] == 1]
                   .groupby("month")
                   .agg(size_bp=("m_cap_lag", "median"),
                        mom_30=("mom_2_12", lambda x: x.quantile(0.3)),
                        mom_70=("mom_2_12", lambda x: x.quantile(0.7))
                        )
                   )
    df = df.join(breakpoints, on="month")
    df["size"] = np.where(df["m_cap_lag"] <= df["size_bp"], "Small", "Big")
    df["mom"] = np.select([df["mom_2_12"] <= df["mom_30"],
                           df["mom_2_12"] > df["mom_70"]],
                          ["Loser", "Winner"], default="Neutral")
    df["inter"] = df["size"] + '_' + df["mom"]
    return df


def build_umd(df: pd.DataFrame) -> pd.DataFrame:
    """Builds the returns on the UMD portfolios and the UMD factor"""
    df = assign_umd_groups(df)
    df["w_ret"] = df["ret_total"] * df["m_cap_lag"]
    sums = df.dropna(subset="ret_total").groupby(["inter", "month"])[["w_ret", "m_cap_lag"]].sum()
    portfolios = (sums["w_ret"] / sums["m_cap_lag"]).unstack(level="inter")
    portfolios["UMD"] = ((portfolios[["Small_Winner", "Big_Winner"]]).mean(axis=1) -
                         (portfolios[["Small_Loser", "Big_Loser"]]).mean(axis=1))
    return portfolios
