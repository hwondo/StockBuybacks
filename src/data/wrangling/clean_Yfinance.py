import pandas as pd
import talib as ta
import os

def compute_RSI(file_path: str, period=91):
    """Load data from parquet and compute RSI."""
    df = pd.read_parquet(file_path)
    rsi_values = ta.RSI(df["Close"].to_numpy().flatten(), timeperiod=period)
    
    rsi_series = pd.Series(rsi_values, index=df.index, name="RSI")
    return rsi_series


def clean_data(df: pd.DataFrame, start_date, end_date):
    """Reindex and fill missing values forward and backward."""
    new_index = pd.date_range(start_date, end_date, freq="D")
    df = df.reindex(new_index)
    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)
    return df


def process_group(symbols: list, start_date, end_date, outfile: str, indir: str, period=91):
    """Merge multiple symbols into single wide DataFrame."""
    rsis = {}
    
    for symbol in symbols:
        file_path = f"{indir}/market/{symbol}.parquet"
        if not os.path.exists(file_path):
            print(f"Missing file for {symbol}")
            continue
        rsi = compute_RSI(file_path, period=period)
        rsis[symbol] = rsi

    # Merge into single DataFrame
    df = pd.DataFrame(rsis)
    df = clean_data(df, start_date, end_date)
    
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    df.to_parquet(outfile)
    print(f"Saved {outfile} with {df.shape[1]} tickers")


def clean_market_data(symbols: list,
                      indicies: list,
                      start_date, 
                      end_date,
                      outdir: str, 
                      indir:str):
    """Main function to clean and merge market data."""
    
    # Merge stocks into one file
    process_group(symbols, start_date, end_date, f"{outdir}/stock_RSI.parquet", indir)

    # Merge indices into one file
    process_group(indicies, start_date, end_date, f"{outdir}/index_RSI.parquet", indir)
