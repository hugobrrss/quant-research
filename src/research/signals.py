"""
Builds momentum-related features and signals
Column	    Description
PERMNO	    Permanent unique identifier assigned to a security by CRSP.
date	    Trading date.
SHRCD	    Share code identifying the type of security (e.g. common stock).
EXCHCD	    Exchange code identifying the listing exchange (NYSE, AMEX, Nasdaq, etc.).
SICCD	    Standard Industrial Classification (SIC) industry code.
TICKER	    Stock ticker symbol.
COMNAM	    Company name.
PRC	        Closing price of the security (always positive - absolute value taken on original variable).
VOL	        Daily trading volume (in shares, in hundreds for standard CRSP stock files).
RET	        Daily regular stock return (decimal format).
DLRET	    Delisting return (decimal format).
SHROUT	    Number of shares outstanding (in thousands).
ret_total   total return consistent with delisting: RET * DLRET (see crsp.py for exact treatment)
m_cap       market cap: PRC * SHROUT
"""

import pandas as pd


def month_end_top_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Returns top n stocks by month-end market cap"""
    month_end_dates = df.groupby(df["date"].dt.to_period("M"))["date"].transform("max")
    df_month_end = df.loc[df["date"] == month_end_dates]
    return (df_month_end.sort_values(by=["date", "m_cap"], ascending=[True, False])
             .groupby("date").head(n).reset_index(drop=True))


def make_wide_table(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Takes the standard daily CRSP data and creates a wide table of total returns
    parameters: df: CRSP data frame from src.research.crsp
                n: market cap cut selection: top n stocks by month-end market cap
    """
    top_n = month_end_top_n(df, n)
    unique_permnos = top_n["PERMNO"].unique().tolist()
    return (df[df["PERMNO"].isin(unique_permnos)].
            pivot(index="date", columns="PERMNO", values="ret_total")
            .rename_axis(columns=None))


def total_return_index(df: pd.DataFrame) -> pd.DataFrame:
    """Takes the wide table of total returns and creates and creates the index"""
    return (1 + df).cumprod()


def momentum(index: pd.DataFrame, k: int, p: int) -> pd.DataFrame:
    """Creates momentum return: from $t-k$ to $t-p$, p>k"""
    if not 1 <= k < p: raise ValueError(f"Invalid momentum parameters")
    return index.shift(k) / index.shift(p) - 1


def rebalance_dates(dates) -> pd.DataFrame:
    """Returns signal and trade dates pairs (last trading day of the week and next trading day)"""
    s = pd.Series(dates, index=dates)
    is_signal = s.groupby(s.dt.to_period("W-FRI")).transform("last") == s

    return (pd.DataFrame({"signal": s[is_signal], "trade": s.shift(-1)[is_signal]})
            .dropna()
            .reset_index(drop=True))


def universe_mask(df: pd.DataFrame, n: int, signal_dates: pd.Series) -> pd.DataFrame:
    """Returns a True/False table indicating stocks in the latest month-end top-n"""
    top_n = month_end_top_n(df, n)[["date", "PERMNO"]].assign(eligible=True)
    month_end_stocks = top_n.pivot(index="date", columns="PERMNO", values="eligible").notna()
    return month_end_stocks.reindex(signal_dates, method="ffill", fill_value=False)