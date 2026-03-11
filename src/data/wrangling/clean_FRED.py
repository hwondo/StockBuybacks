# _1_WranglingFRED.py

import pandas as pd
import os
import warnings

def clean_fred_data(series: dict, 
                    start_date: str, end_date: str,
                    outdir, indir):
    """Merge multiple FRED series, reindex daily, and fill missing values."""
    
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # Set output directory
    outfile = f"{outdir}/fred_data.parquet"

    dfs = []
    for name in series.keys():
        path = f"{indir}/fred/{name}.parquet"
        if not os.path.exists(path):
            print(f"Missing {path}, skipping {name}")
            continue
        df = pd.read_parquet(path)
        dfs.append(df)

    # Merge all series into one DataFrame
    fred_data = pd.concat(dfs, axis=1)

    # Reindex to daily frequency
    new_index = pd.date_range(start_date, end_date, freq="D")
    fred_data = fred_data.reindex(new_index)

    # Fill forward/backward
    fred_data.ffill(inplace=True)
    fred_data.bfill(inplace=True)

    # Save merged file
    os.makedirs(os.path.dirname(outdir), exist_ok=True)
    fred_data.to_parquet(outfile)
    print(f"Saved merged FRED dataset to {outfile}")
    
    
