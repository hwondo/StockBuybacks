import pandas as pd
from fredapi import Fred

def get_fred_single(series_name: str, series_id: str,
                  start_date: str, end_date: str,
                  fred_api_key) -> pd.DataFrame:
    
    """Download data from FRED API for a given series ID."""
    fred = Fred(api_key=fred_api_key)

    series = fred.get_series(
        series_id,
        observation_start=start_date,
        observation_end=end_date
    )

    df = pd.DataFrame(series, columns=[series_name])
    df.index.name = "Date"
    return df


def get_fred_data(series: dict, start_date: str, end_date: str, fred_api_key, outdir):
    """Download all requested FRED series and save individually as parquet."""

    for name, sid in series.items():
        try:
            df = get_fred_single(name, sid, start_date, end_date, fred_api_key)
            df.to_parquet(f"{outdir}/fred/{name}.parquet")
            print(f"Saved {name} ({sid}) to {outdir}/fred/{name}.parquet")
        except Exception as e:
            print(f"Failed to download {name} ({sid}): {e}")
    return None

