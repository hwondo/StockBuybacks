import pandas as pd
from sklearn.model_selection import train_test_split

def train_test_valid(data: pd.DataFrame):
    # Features and Quarters to be removed
    remove_features = ['PaymentsofDividendsCommonStock','InventoryNet']
    remove_quarters = [[2012,1],[2012,2]]
    
    # Create features and target columns
    X_columns = data.columns.to_list()
    X_columns = [col for col in X_columns if col not in ['Buybacks']+remove_features]
    y_column = ['Buybacks','symbol','quarter']

    # Create feature and target dataframes with lag alignment:  X uses rows[:-1], y uses rows[1:]
    # Note: Data is already sorted by symbol and quarter
    X_df = data.loc[0:data.shape[0]-2,X_columns]
    y_df = data.loc[1:data.shape[0]-1,y_column]

    # Ensure that the symbols in X and y match
    index = [x_sym == y_sym for x_sym,y_sym in zip(X_df['symbol'],y_df['symbol'])]
    X_df = X_df[index]
    y_df = y_df[index]
    
    # Remove unwanted quarters
    index = (~X_df['quarter'].isin(remove_quarters).values) & (~y_df['quarter'].isin(remove_quarters).values)
    X_df = X_df[index]
    y_df = y_df[index]

    # Drop rows with missing values 
    select_index = (X_df.notna().all(axis=1).values) & (y_df.notna().all(axis=1).values)
    X_df = X_df[select_index]
    y_df = y_df[select_index]

    # Remove columns from y_df
    y_df = y_df[['Buybacks']]

    # Create train, test and validation set
    X_df, X_valid, y_df, y_valid = train_test_split(
        X_df, y_df, test_size=0.1, random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_df, test_size=0.25, random_state=42
    )
    
    return X_train, y_train, X_test, y_test, X_valid, y_valid


def prepare_ml_data(data_dir: str):
    # Load dataset
    data = pd.read_parquet(f"{data_dir}/final_data.parquet")
    
    # Split dataset
    X_train, y_train, X_test, y_test, X_valid, y_valid = train_test_valid(data)
    
    # Save split dataset
    X_train.to_parquet(f'{data_dir}/X_train.parquet')
    y_train.to_parquet(f'{data_dir}/y_train.parquet')

    X_test.to_parquet(f'{data_dir}/X_test.parquet')
    y_test.to_parquet(f'{data_dir}/y_test.parquet')

    X_valid.to_parquet(f'{data_dir}/X_valid.parquet')
    y_valid.to_parquet(f'{data_dir}/y_valid.parquet')
    
    print("Saved train, test and validation sets in data/processed")