import yaml

import os
import sys
from pathlib import Path

# Set working directory to root/src
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
os.chdir(script_dir)

# --- Import Functions --- #

# Download data
from data.download.download_fred import get_fred_data
from data.download.download_sec import get_sec_data 
from data.download.download_yfinance import get_market_data

# Wrangle data
from data.wrangling.clean_FRED import clean_fred_data
from data.wrangling.clean_SEC import clean_sec_data
from data.wrangling.clean_Yfinance import clean_market_data
from data.wrangling.combine import combine_data
from data.wrangling.prepare_ml import prepare_ml_data

# Tune model
from models.tune import main as tune_main


# --- Import Inputs --- #

# Load config file
with open("../input/config.yaml", "r") as f:
    config = yaml.safe_load(f)    
    # Load keys
    FRED_API = config['FRED_API_KEY']
    SEC_USR = config['SEC_USER']
    
    # Load dates
    START_DATE = config['start_date']
    END_DATE = config['end_date']
    
    # Load data labels
    fred_series = config['fred_series']
    financials = config['sec_labels']
    
    # Load directories
    d = config['directories']
    
    RAW_DATA_DIR = d['raw']
    INTERIM_DATA_DIR = d['interim']
    PROCESSED_DATA_DIR = d['processed']
    LOGS_DIR = d['logs']
    GRID_DIR = d['grids']

    
# Load ticker from index list file
with open("../input/indices_tickers.txt") as f:
    indices = f.read().splitlines()

# Load ticker from stock list file
with open("../input/stock_tickers.txt") as f:
    symbols = f.read().splitlines()
    
def main(download = False, wrangle = False, tune = False):
    # --- Download --- #
    if download:

        # Download economic data from FRED API
        get_fred_data(fred_series,
                    START_DATE,END_DATE,FRED_API,
                    RAW_DATA_DIR)

        # Download financial data from SEC API
        get_sec_data(symbols,financials,
                    SEC_USR,
                    RAW_DATA_DIR,LOGS_DIR) 

        # Download market data from Yahoo Finance 
        get_market_data(symbols+indices,
                        START_DATE,END_DATE,
                        RAW_DATA_DIR)
    
    # --- Wrangle --- #
    if wrangle:

        # Clean data
        clean_fred_data(fred_series,
                        START_DATE,END_DATE,
                        INTERIM_DATA_DIR,RAW_DATA_DIR)

        clean_sec_data(symbols,financials,
                    START_DATE,END_DATE, SEC_USR, 
                    INTERIM_DATA_DIR,RAW_DATA_DIR,LOGS_DIR)

        clean_market_data(symbols,indices,
                        START_DATE,END_DATE,
                        INTERIM_DATA_DIR,RAW_DATA_DIR)

        # Merge all cleaned data
        combine_data(PROCESSED_DATA_DIR,INTERIM_DATA_DIR,LOGS_DIR)
        
        ## Run EDA notebook here
    
    # --- Tune --- #
    if tune:
         # Prepare data for ML
        prepare_ml_data(PROCESSED_DATA_DIR)    
        
        # Tune models
        tune_main(PROCESSED_DATA_DIR,GRID_DIR,
                  train = True, 
                  evaluate_model = True)
    

if __name__ == "__main__":
    main(download = False, 
         wrangle = False,
         tune= False) 