A data processing and machine learning pipeline for predicting stock buybacks.

Author: Hosea Wondo (hosea.wondo@gmail.com)

## Functions
- Download stock data from Yahoo Finance and indices
- Download financials from SEC filings
- Download economic data from FRED
- Clean and wrangle datasets
- Combine multiple sources into a unified dataset
- Prepare data for machine learning
- Hyperparameter tuning for multiple ML models

More details in notebooks/Report.ipynb.

## Usage

Required packages and versions listed in requirements.txt

In /input/config.yml:
- specify start and end date for analysis 
- specify data from FRED and SEC to be extracted (see Data sources)

In /input/indices_tickers.txt 
- specify symbols for indices to include in analysis

In /input/stock_tickers.txt
- specify company symbols to include in analysis

## Directory Structure

Stock_Buybacks/
├── data/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── input/
│   ├── config.yaml
│   ├── indices_tickers.txt
│   └── stock_tickers.txt
├── notebooks/
│   ├── EDA.ipyb
│   └── Report.ipynb
├── src/
│   ├── data/
│   │   ├── download/
│   │   └── wrangling/
│   └── models/
├── README.md
└── requirements.txt


## Data sources

- SEC: Company filings (10-K, 10-Q)
- Yahoo Finance: Stock market data
- FRED: Economic indicators
