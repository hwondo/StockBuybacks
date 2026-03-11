import warnings
import logging
import os

import requests

import pandas as pd
import numpy as np

import datetime as dt

# Global variables
MAP = None
HEADERS = {"User-Agent": None}

# ----------------- Logging ----------------- #
def setup_logger(log_dir: str, filename: str = "clean_SEC_out.log") -> None:
    """Configure logging to write errors directly to a file."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, filename)

    logging.basicConfig(
        filename=log_path,
        filemode="w",  # overwrite each run
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


# ----------------- SEC Helpers ----------------- #

def symbol_to_cik(input: str, headers=None) -> str:
    """Maps symbol into CIK and vice versa"""
    global MAP, HEADERS
    if headers is None:
        headers = HEADERS

    if MAP is None:
        url = "https://www.sec.gov/files/company_tickers.json"
        MAP = requests.get(url, headers=headers).json()

    # Map symbol to CIK
    for entry in MAP.values():
        if entry['ticker'] == input:
            return str(entry['cik_str']).zfill(10)

    # Map CIK to symbol
    for entry in MAP.values():
        if str(entry['cik_str']).zfill(10) == input:
            return str(entry['ticker'])

    return None

def get_submissions(cik: str) -> dict:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    return requests.get(url, headers=HEADERS).json()


# ----------------- Reporting ----------------- #

# def reporting_rate(sec_data) -> tuple[int,int,int,int]:
#     # Calculate number of quarters expected in selected years

#     expected_quarters = sec_data['quarter'].unique().shape[0]

#     # Count number of entries with priod of approx. 90, 180, 270 and 360 days
#     quarter = (sec_data['time_period'].dt.days <= 110).sum()
#     half = sum([time.days <= 200 for time in sec_data['time_period']]) - quarter
#     three_quarter = sum([time.days <= 290 for time in sec_data['time_period']]) - half - quarter
#     annual = sum([time.days > 290 for time in sec_data['time_period']]) 
    
#     # Calculate proprtion of reporting periods with respect to expected number of quarters
#     proportion = [quarter, half, three_quarter, annual]
#     proportion = [count/expected_quarters for count in proportion]

#     return proportion

def reporting_rate(sec_data: pd.DataFrame) -> list[float]:
    """
    Calculate the proportion of reports that correspond to quarterly,
    half-year, three-quarter, or annual reporting within a year.
    """
    expected_quarters = sec_data["quarter"].nunique()

    days = sec_data["time_period"].dt.days
    quarter = (days <= 110).sum()
    half = ((days <= 200).sum()) - quarter
    three_quarter = ((days <= 290).sum()) - half - quarter
    annual = (days > 290).sum()

    counts = [quarter, half, three_quarter, annual]
    return [count / expected_quarters for count in counts]


def reporting_type(reporting_rate: tuple[int,int,int,int]) -> str:
    # Determine best frequency of reporting to be used 
    
    # Check for quarterly reporting 
    if reporting_rate[0] >= 0.8:
        return 'quarterly'
    # Check for cumlative reporting
    elif sum([rate >=0.2 for rate in reporting_rate]) == 4:
        return 'cumalative'
    else:
        return 'insufficient data'
    
# ----------------- Cleaning ----------------- #
    

def latest_filing(sec_data, unique_list: list):
    # Drop dupliactes by choosing latest report with most recent filing date
    
    sec_data = sec_data.sort_values(by='filed',ascending=True) # sort by filing date
    sec_data = sec_data.drop_duplicates(subset = unique_list, keep='last') # with duplicates, choose latest filing 
    
    return sec_data

def fill_na(sec_data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in dataframe using linear interpolation and backfilling"""
    sec_data = sec_data.copy()
    
    # Sort by quarter or end date
    try:
        sec_data.sort_values(by='quarter', inplace=True)
    except KeyError:
        sec_data.sort_values(by='end', inplace=True)
    
    # Fill missing values via linear interpolation and backfilling
    sec_data.interpolate(method='linear', inplace=True)
    sec_data.ffill(inplace=True)
    
    return sec_data

# def fill_end_dates(data, dfs):
#     """
#     Fill missing values in data['end'] using other DataFrames in dfs,
#     matching on the 'quarter' column.
#     """
#     # Ensure we track progress
#     stop = 1
    
#     # Keep filling until no NaNs or all dfs are used
#     while data['end'].isna().sum() > 0 and stop < len(dfs):
#         # Get the current DataFrame to use for filling
#         fill_source = dfs[stop]
        
#         # Prepare fill data: unique end dates by quarter
#         fill_data = fill_source.set_index('quarter')['end'].drop_duplicates()
        
#         # Fill NaNs in data['end'] using the current fill_data
#         data_end_indexed = data.set_index('quarter')['end']
#         data_end_filled = data_end_indexed.fillna(fill_data)
        
#         # Update the 'end' column in original data
#         data['end'] = data_end_filled.reset_index()['end']
        
#         # Move to next DataFrame
#         stop += 1
#     return data

def fill_end_dates(data, dfs):
    """
    Fill missing 'end' values in data using other DataFrames in dfs,
    matching on the 'quarter' column.
    """
    # Keep 'end' as index for easier filling
    data = data.copy()
    data = data.set_index("quarter")

    # Try filling from each dataframe in sequence
    for df in dfs[1:]:  # skip dfs[0], already merged
        fill_data = df.drop_duplicates("quarter").set_index("quarter")["end"]
        data["end"] = data["end"].fillna(fill_data)

        # Stop early if no NaNs left
        if data["end"].isna().sum() == 0:
            break

    return data.reset_index()


def missing_buyback(sec_data: pd.DataFrame) -> pd.DataFrame:
    """Process missing buyback data"""
    # Fill missing values with 0 
    sec_data['val'] = sec_data['val'].fillna(0)
    # Fill missing labels 
    sec_data['financials'] = sec_data['financials'].fillna("PaymentsForRepurchaseOfCommonStock")
    
    # Create 'start' column with date = 91.5 days before end date
    na_start_dates = sec_data['end'] - pd.to_timedelta(91.5, unit='d')
    sec_data['start'] = sec_data['start'].fillna(na_start_dates)
        
    return sec_data


# ----------------- Quarter ----------------- #

def get_fiscal_year_end(cik: str) -> tuple[int, int]:
    """Obtain last date of a company's fiscal year"""
    try:
        int(cik)
    except:
        cik = symbol_to_cik(cik)
        
    subs = get_submissions(cik)
    fye = subs.get("fiscalYearEnd") or subs.get("fye")
    if isinstance(fye, str) and len(fye) == 4 and fye.isdigit():
        return int(fye[:2]), int(fye[2:])
    
# def fiscal_quarter(dates, symbol='calendar'):
#     """
#      Inputs a list of dates and outputs the fiscal quarter for company with ticker 'symbol.
#      If symbol is set to 'calendar', use calendar quarters
#     """
#     if symbol == 'calendar':
#         fiscal_end_month, fiscal_end_day = 12, 31
#     else:
#         fiscal_end_month, fiscal_end_day = get_fiscal_year_end(symbol)

#     fiscal_quarters = []
#     for date in dates:
#         # Determine the fiscal year: it's the year in which the fiscal period ends
#         fy = date.year
#         if date.month > fiscal_end_month:
#             fy += 1
#         # Determine quarter
#         q = ( ((date.month - fiscal_end_month) - 2) % 12 ) // 3 + 1
#         fiscal_quarters.append((fy, q))
#     return fiscal_quarters


def fiscal_quarter(dates, symbol="calendar"):
    """
    Vectorized version: return fiscal year and quarter for each date.
    """
    
    # Get fiscal year end month and day
    if symbol == "calendar":
        fiscal_end_month, fiscal_end_day = 12, 31
    else:
        fiscal_end_month, fiscal_end_day = get_fiscal_year_end(symbol)

    # Ensure dates is a pandas Series 
    dates = pd.Series(pd.to_datetime(dates))
    
    # Year and Quarter Calculation
    fiscal_year = dates.dt.year + (dates.dt.month > fiscal_end_month)
    quarter = (((dates.dt.month - fiscal_end_month - 2) % 12) // 3) + 1

    return list(zip(fiscal_year, quarter))

def generate_quarters(sec_data,symbol,start_date,end_date) -> pd.DataFrame:
    """Generate tuple containing year and quarter ranging from start_quarter to end_quarter (inclusive)"""
    
    # Add fiscal quarter column
    sec_data['quarter'] = fiscal_quarter(sec_data['end'], symbol)

    # Obtain start and end quarter from start date and end date 
    start_quarter, end_quarter = fiscal_quarter(pd.to_datetime([start_date,end_date]),symbol)
    
    # Generate complete list of quarters
    quarters = []
    year, quarter = start_quarter
    while (year, quarter) <= end_quarter:
        quarters.append((year, quarter))
        # Increment quarter and year as needed
        if quarter == 4:
            year += 1
            quarter = 1
        else:
            quarter += 1
            
    # convert list to dataframe
    complete_quarters =  pd.DataFrame({'quarter': quarters})
    
    # merge with original dataframe
    complete_data =  complete_quarters.merge(sec_data, how = 'left', on=['quarter'])
    complete_data['symbol'].fillna(symbol,inplace=True)
    
    return complete_data


# ----------------- Process Data ----------------- #

def filter_data(sec_data: pd.DataFrame, symbol: str, label: str, start_date: dt.date, end_date: dt.date) -> pd.DataFrame:
    # Select relevant rows
    select_index = (sec_data['symbol']==symbol)&(sec_data['financials']==label)
    sec_data = sec_data[select_index].copy()
    
    # Convert report 'end' and 'filing' date to datetime
    sec_data.loc[:, 'end'] = pd.to_datetime(sec_data['end'])
    sec_data.loc[:, 'filed'] = pd.to_datetime(sec_data['filed'])
    
    # Filter out irrelevant years 
    select_index = (sec_data['end'] > pd.Timestamp(start_date)) & (sec_data['end'] <= pd.Timestamp(end_date))
    sec_data = sec_data[select_index]

    # Filter out non 10-K or 10-Q reports
    sec_data = sec_data[sec_data["form"].isin(["10-K", "10-Q"])].copy()
    
    # Select most recent report for duplicate end dates
    try:
        sec_data = latest_filing(sec_data,['start','end'])
    except KeyError:
        sec_data = latest_filing(sec_data,['end'])

    return sec_data


def process_quarterly_reports(sec_data: pd.DataFrame) -> pd.DataFrame:
            # Select quarterly reports
            select_index = (sec_data['time_period'].dt.days < 110) & (sec_data['time_period'].dt.days > 70)            
            sec_data = sec_data[select_index]
            
            # Get latest filing when encountering duplicates
            sec_data = latest_filing(sec_data,['quarter'])
            
            return sec_data

# def process_cumulative_reports(sec_data: pd.DataFrame) -> pd.DataFrame:
#             # Unpack year and quarter
#             sec_data['Year'] = [years for years, _ in sec_data['quarter']]
            
#             # Cumulative subtraction within year
#             sec_data = sec_data.sort_values(by='quarter')
#             sec_data['val'] = sec_data.groupby(by='Year')['val'].transform(lambda x: abs(np.subtract.accumulate(x)))
            
#             return sec_data 

def process_cumulative_reports(sec_data: pd.DataFrame) -> pd.DataFrame:
    # Unpack year and quarter
    sec_data['Year'] = [years for years, _ in sec_data['quarter']]
    
    # Sort by quarter
    sec_data = sec_data.sort_values(by='quarter')

    # Convert cumulative to quarterly difference
    sec_data['val'] = (
        sec_data.groupby('Year')['val'].diff() # calculate difference within each year
        .clip(lower=0) # ensure no negative values
        .fillna(sec_data['val']) # for first quarter, keep original value
    )

    return sec_data


def process_start(sec_data: pd.DataFrame, symbol: str, label: str):
    sec_data = sec_data.copy()
    
    # Convert to datetime and 
    sec_data['end'] = pd.to_datetime(sec_data['end'], errors='coerce')
    sec_data['start'] = pd.to_datetime(sec_data['start'], errors='coerce')

    #calculate reporting period
    sec_data['time_period'] = sec_data['end'] - sec_data['start']

    # Get latest filing when encountering duplicates
    sec_data = latest_filing(sec_data, ['quarter','time_period'])

    # Obtain best reporting frequency
    rate = reporting_rate(sec_data)
    reporting_period = reporting_type(rate)

    # Process quarterly reports
    if reporting_period == 'quarterly':
        sec_data = process_quarterly_reports(sec_data)
        return sec_data, True

    # Process cumulative reports
    elif reporting_period == 'cumalative':
        sec_data = process_cumulative_reports(sec_data)
        return sec_data, True

    # Insufficient data
    else:
        raise ValueError(
            f"Unable to determine reporting type for {label} for {symbol}. "
            f"Proportion of 3, 6, 9, and annual reports: {rate}"
        )

    
def combine_data(dfs: list) -> pd.DataFrame:
    """
    Inputs list of dataframes and combines them into one dataframe.
    Outputs a dataframe with 'quarter' columns and new 'val' column giving value for that quarter.
    """
    # Combine into one table
    data = pd.concat(dfs)

    # Get latest filing for each quarter and financial
    data = latest_filing(data, ['quarter', 'symbol', 'financials'])
        
    # Turn into wide form
    data = data.dropna(subset = ['quarter','symbol','financials'])
    data = pd.pivot(data, index=['quarter','symbol'], columns='financials', values='val')
    data.reset_index(inplace=True)
    
    # Reintroduce 'end' dates from dfs
    ends = dfs[0][['end','quarter']]
    data = data.merge(ends, how='left', on=['quarter'])
    data = fill_end_dates(data,dfs)
    
    # Fill missing buyback entries with 0
    nan_repurchases_index = data[['PaymentsForRepurchaseOfCommonStock','end']].isna().sum(axis=1) == 2
    data.loc[nan_repurchases_index, 'PaymentsForRepurchaseOfCommonStock'] = 0
    
    return data


# ----------------- Main Functions ----------------- #

def process_financials(raw_data: pd.DataFrame, symbol: str, 
                       start_date: str,end_date: str, 
                       financials: list) -> pd.DataFrame:
    """Process financials for a single company"""

    # Convert input years to datetime dates
    # start_date = dt.datetime.strptime(start_date,"%Y-%m-%d").date()
    # end_date = dt.datetime.strptime(end_date,"%Y-%m-%d").date()

    # Empty list to staore processed data
    dfs = []
    for label in financials:
        # Filter data
        df = filter_data(raw_data, symbol, label, start_date, end_date)

        # Generate data with complete quarters         
        df = generate_quarters(df,symbol, start_date,end_date)
        
        # Process missing buyback data
        if label == 'PaymentsForRepurchaseOfCommonStock':   
            df = missing_buyback(df)
        
        # Process data with start period
        if sum(df['start'].notna())>0:
            df, sucess = process_start(df, symbol, label)
            
            if sucess == False:
                return None, symbol
              
        # Fill NA for missing quarters via linear interporlation and backfilling
        df = fill_na(df)
        
        # Select relevant columns
        df = df[['end','quarter','val','financials','symbol','filed']]

        dfs.append(df)
    
    # Combine into one dataframe
    data = combine_data(dfs)

    return data, symbol

    
def process_financials_multi(raw_data: pd.DataFrame, start_date:str, end_date:str, symbols: list, financials: list):
    '''Process financials for multiple companies'''
    warnings.filterwarnings('ignore', category=FutureWarning)

    # Create dataframe
    dfs, problem_symbols  = [], []

    # Generate company data for tickers and combine into a single data frame
    for symbol in symbols:
            try:
                df, sym = process_financials(raw_data, symbol, start_date, end_date, financials)
                if df is not None:
                    dfs.append(df)
                else:
                    problem_symbols.append((sym, "No data processed"))
            except Exception as e:
                problem_symbols.append((symbol, str(e)))
            
            print(f"Completed processing for {symbol}.")

    return dfs, problem_symbols

# ----------------- Main Script ----------------- #


def clean_sec_data(symbols: list, financials: dict, 
                   start_date: str,end_date: str, sec_usr_agent: str, 
                   output_dir: str, input_dir: str, log_dir: str):
    
    # Define global variables
    global MAP, HEADERS
    MAP = None
    HEADERS = {"User-Agent": sec_usr_agent}
    
    # Setup logging
    setup_logger(log_dir) 
    
    # Get financial labels
    financial_label = list(financials.values())
    
    # Import data
    raw_data_path = f"{input_dir}/financials.parquet"
    raw_data = pd.read_parquet(raw_data_path)
    
    # Process financial data
    dfs, problem_symbols = process_financials_multi(
        raw_data, start_date, end_date, symbols, financial_label
        )
    
    # Log problematic symbols
    for problem in problem_symbols:
        logging.info(f"Problems encountered {problem[0]}: {problem[1]}")
    
    # Combine and dataframes
    if len(dfs) > 0:
        combined = pd.concat(dfs)
        combined.to_parquet(f"{output_dir}/company_data.parquet", index=False)
        # Print success message
        print(f"Successfully processed data for {len(dfs)} companies.")
