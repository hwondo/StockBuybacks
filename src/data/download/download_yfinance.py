import yfinance as yf
import pandas as pd
import warnings

def get_market_data(symbols, start_date, end_date, outdir, frequency="1d"):
    warnings.filterwarnings('ignore', category=FutureWarning)
    
    for symbol in symbols:
        df = yf.download(symbol, start=start_date, end=end_date, interval=frequency, progress=True)
        df.to_parquet(f"{outdir}/market/{symbol}.parquet")