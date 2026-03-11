import requests
import pandas as pd
import datetime as dt
import warnings
import sys

# --- Functions to donwload financials (single) --- #
def symbol_to_cik(input: str, header) -> str:
    """Maps symbol into CIK and vice versa"""
    global Map
    try:
        type(Map)
    except:    
        url = "https://www.sec.gov/files/company_tickers.json"
        Map = requests.get(url, headers=header).json()
    for entry in Map.values():
        if entry['ticker'] == input:
            return str(entry['cik_str']).zfill(10)
    for entry in Map.values():
        if str(entry['cik_str']).zfill(10) == input:
            return str(entry['ticker'])
    return None

def get_financials_raw(symbol: str, financials: list, header):
    """
    Download data from a list of financials for a single stock
    Note: financials may be listed with differnet labels and units. 
    """
    
    # Prepare URL to request data
    cik = symbol_to_cik(symbol, header)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    response = requests.get(url, headers=header).json()

    raw_dfs = []

    # Get financials for a list of labels (see note above)
    for label in financials:
        try:
            fact = response["facts"]["us-gaap"][label]["units"]
        except KeyError:
            print(f"Label {label} not found for {symbol}")
            continue
        
        # Get data for all units (see note above)
        for unit, fact_value in fact.items():
            df = pd.DataFrame(fact_value)
            df['symbol'] = symbol
            df['financials'] = label
            df['unit'] = unit
            
            raw_dfs.append(df)

    return raw_dfs

# --- Functions to Download Financials (multi) --- #

def download_multiple_symbols(symbols: list, financials: list, header, output_file="financials.parquet"):
    
    dfs = []

    # Loop over symbols
    for symbol in symbols:
        try:
            df = get_financials_raw(symbol, financials, header)
            dfs.extend(df)
        except Exception as e:
            print(f"Unexpected error for {symbol}: {e}")

    final_df = pd.concat(dfs, ignore_index=True)
    
    final_df.to_parquet(output_file, index=False)
    print(f"Financials saved to {output_file}")

def get_sec_data(symbols: list, financials: dict, sec_usr: str, outdir: str, outlog: str):
    """
    Wrapper function to download_multiple_symbols with logging.
    """
    warnings.filterwarnings('ignore', category=FutureWarning)

    financial_list = list(financials.values())
    header = {'User-Agent': sec_usr}
            
    # Save original stdout & stderr
    o_stdout = sys.stdout
    o_stderr = sys.stderr

    with open(f'{outlog}/SEC_download_out.txt', 'w') as file:
        sys.stdout = file
        sys.stderr = file  
        
        # Main function call
        download_multiple_symbols(
            symbols,
            financial_list,
            header,
            output_file=f"{outdir}/financials.parquet"
        )

    # Restore  original stdout & stderr
    sys.stdout = o_stdout
    sys.stderr = o_stderr



