import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

def merge(company_data: pd.DataFrame, stock_RSI_data: pd.DataFrame, indicies_RSI_data: pd.DataFrame,fed_data: pd.DataFrame):
    # Create unified symbol list
    symbol_fundamental = set(company_data.symbol.dropna())
    symbol_market = set(stock_RSI_data.columns)
    symbol_list = list(symbol_fundamental & symbol_market)


    # Move 'end' date from index to column
    try:
        fed_data.reset_index(names='end', inplace=True)
        indicies_RSI_data.reset_index(names='end', inplace=True)
        stock_RSI_data.reset_index(names='end', inplace=True)
    except:
        pass 

    # Combine fed data with indicies data
    market_data = (
        indicies_RSI_data.merge(fed_data,on='end',how='left')
    )

    # Convert data into long form
    stock_RSI_long = pd.melt(stock_RSI_data,
                            id_vars='end', var_name='symbol', 
                            value_name='stock_RSI', 
                            value_vars=symbol_list)


    # Merge data with company data
    data = company_data.merge(market_data,on='end',how='left')
    data = data.merge(stock_RSI_long,on=['end','symbol'],how='left')

    # Sort by quarter and symbol
    data['quarter'] = [list(q) for q in data['quarter']]
    data.sort_values(by=['symbol','end'],inplace=True)
    data.reset_index(drop=True,inplace=True)

    # Clean columns
    try:
        data = data.rename(columns={"PaymentsForRepurchaseOfCommonStock":"Buybacks"})
        data = data.drop('nan',axis=1)
    except:
        pass
    
    return data 
    
    
def NaNs_check(data: pd.DataFrame, logdir: str):    
    # Check NaNs
    na_check = data.copy()
    na_check['quarter'] = [f"{year}-Q{q}" for year, q in na_check['quarter']] # Format quarter for plotting

    # Group by quarter
    na_prop = na_check.drop(columns='quarter').isna().groupby(na_check['quarter']).mean()

    # Mean proportion across all columns per quarter
    na_prop['proportion'] = na_prop.mean(axis=1)
    na_prop = na_prop.reset_index()

    # Create barplot 
    plt.figure(figsize=(12,6))
    plt.title("Proportion of NaNs in Final Data by Quarters")  
    plt.xticks(rotation=90) 
    sns.barplot(x='quarter',y='proportion', data=na_prop)
    plt.savefig(f'{logdir}/NaNs_quarter.png',bbox_inches = "tight")
    
    # Calculate proportion of NaNs by features
    na_prop = na_check.isna().mean(axis=0) 
    
    # Create barplot 
    plt.figure(figsize=(12,6))
    plt.title("Proportion of NaNs in Final Data by Features")  
    plt.xticks(rotation=90)  
    sns.barplot(na_prop)
    plt.savefig(f'{logdir}/NaNs_feature.png',bbox_inches = "tight")
    
    
def combine_data(outdir: str,indir: str, logdir: str):
    # Import fed data
    fred_df = pd.read_parquet(f'{indir}/fred_data.parquet')

    # Import market data
    indicies_df = pd.read_parquet(f'{indir}/index_RSI.parquet')
    stock_df = pd.read_parquet(f'{indir}/stock_RSI.parquet')

    # Import company data 
    company_df = pd.read_parquet(f'{indir}/company_data.parquet')

    # Merge data into a single dataframe
    data = merge(company_data= company_df,
                 stock_RSI_data= stock_df,
                 indicies_RSI_data= indicies_df,
                 fed_data= fred_df)
    
    # Save data
    data.to_parquet(f"{outdir}/final_data.parquet")
    
    # Print success message
    print(f"Merged data. Saved in {outdir}/final_data.parquet.")
    
    # Check for NaNs
    NaNs_check(data,logdir)