""" Fetch data from FRED """
import pandas as pd
import time
import logging
from fredapi import Fred
from dotenv import load_dotenv
import os
import yaml
from src.paths import MACRO_UNIVERSES_FILE, ENV_FILE

logger = logging.getLogger(__name__)

load_dotenv(ENV_FILE)
fred = Fred(api_key=os.getenv("FRED_API_KEY"))


def fetch_fred_series(series_ids: list[str],
                      start_date: str = None,
                      end_date: str = None) -> pd.DataFrame:
    """
    Args:
        - series_ids: FRED series id inserted as list
        - start_date: format 'YYYY-MM-DD'
        - end_date: format 'YYYY-MM-DD'
    Returns:
        - a DataFrame with columns date, value, series_id
          the index is NOT the date on purpose, to anticipate multiple series fetching with different dates and frequency
    """
    if not isinstance(series_ids, list):
        series_ids = [series_ids]

    all_df = []
    for series_id in series_ids:
        try:
            raw = fred.get_series(series_id=series_id, observation_start=start_date, observation_end=end_date)
            df = raw.reset_index()
            df.columns = ['date', 'value']
            df['series_id'] = series_id

            logger.info(f"Fetched {len(df)} observation for FRED series {series_id}")
            all_df.append(df)

        except Exception as e:
            logger.warning(f"Failed to fetch FRED series {series_id}: {e}")

        time.sleep(0.5)

    if all_df:
        return pd.concat(all_df)
    else:
        return pd.DataFrame()


def fetch_macro_universe(group_names: list[str], start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    This function fetches all the variables from a macro universe, defined in a YAML file.
    Args:
        - group_name: name of the macro universe, must be in MACRO_UNIVERSES_FILE
        - start_date: format 'YYYY-MM-DD'
        - end_date: format 'YYYY-MM-DD'
    """
    with open(MACRO_UNIVERSES_FILE, "r") as f:
        config = yaml.safe_load(f)

    series_ids = []
    for group_name in group_names:
        series_id_group = list(config[group_name].keys())
        series_ids.extend(series_id_group)

    return fetch_fred_series(series_ids, start_date, end_date)
