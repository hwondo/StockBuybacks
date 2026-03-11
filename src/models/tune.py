import os

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import root_mean_squared_error, classification_report

from joblib import load

from models.rf import tune_rf_regression, tune_rf_classification
from models.svm import tune_svm_classification
from models.fnn import tune_FNN

def pre_ml_data(X_data: pd.DataFrame, y_data: pd.DataFrame, X_scalar = None, y_scalar = None):
    """
    Clean and scale feature and target data for ML.
    """
    
    # Remove redunant features
    drop_cols = ['quarter','end','symbol']
    feature_cols = [x for x in X_data.columns if x not in drop_cols]

    X_data = X_data[feature_cols]
    y_data = y_data[['Buybacks']]

    # Fit new scalars is not provided
    if X_scalar == None and y_scalar == None:
        X_scalar, y_scalar = StandardScaler(), StandardScaler()
        X_data, y_data = X_scalar.fit_transform(X_data), y_scalar.fit_transform(y_data)
        y_data = y_data.ravel() # change shape to (n_samples,)
        
        return X_data, y_data, X_scalar, y_scalar
    else:
        X_data, y_data = X_scalar.transform(X_data), y_scalar.transform(y_data)
        y_data = y_data.ravel() # change shape to (n_samples,)
        
        return X_data, y_data

def weight(y_train_cat):
    '''Add weights for unbalanced target'''
    weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_cat), y=y_train_cat)
    class_weights = {0: weights[0], 1: weights[1]}
    
    return class_weights      
    
def import_data(data_dir: str):
    # Import data
    X_train = pd.read_parquet(f"{data_dir}/X_train.parquet")
    y_train = pd.read_parquet(f"{data_dir}/y_train.parquet")

    X_test = pd.read_parquet(f"{data_dir}/X_test.parquet")
    y_test = pd.read_parquet(f"{data_dir}/y_test.parquet")
    
    # Create categorical variable
    y_train_cat = (y_train['Buybacks']>0).astype(int).to_numpy()
    y_test_cat = (y_test['Buybacks']>0).astype(int).to_numpy()

    # Scale data
    X_train, y_train, x_scale, y_scale = pre_ml_data(X_train,y_train)
    X_test, y_test = pre_ml_data(X_test,y_test,x_scale,y_scale)
    
    return X_train, y_train, y_train_cat, X_test, y_test, y_test_cat    

    
def evaluate(grid_search, X_test, y_test, label: str, task='classifier',reportdir="../output/reports"):
    """Evaluate best model from grid search and save results to file."""
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # --- Generate report --- #
    if task == 'classifier':
        report = classification_report(y_test, y_pred, zero_division=0)
        output_file = f"{reportdir}/{label}_results.txt"
        score_name = "Best CV F1 Score"

    elif task == 'regression':
        y_pred = y_pred.ravel()  
        rmse = root_mean_squared_error(y_test, y_pred)
        report = f"RMSE: {rmse:.4f}"
        output_file = f"{reportdir}/{label}_results.txt"
        score_name = "Best CV MSE"

    # Save to File --- #
    with open(output_file, 'w') as f:
        print("Best Parameters:", grid_search.best_params_, file=f)
        print(score_name + ":", grid_search.best_score_, file=f)
        print(report, file=f)


def main(data_dir: str, model_dir: str,
         train = True, evaluate_model = True):
    # ----------------- Load and preprocess data ----------------- #

    # Load data
    X_train, y_train, y_train_cat, X_test, y_test, y_test_cat = import_data(data_dir)
    
    # weights for imbalanced target
    class_weights = weight(y_train_cat)

    # ----------------- Grid Search ----------------- #
    """ 
    Parameter grid stored in models/param.py.
    Output files stored in output/grid_search folder.
    """
    if train:
        # Randomforest classification
        tune_rf_classification(X_train, y_train_cat, class_weights=class_weights,outdir=model_dir)
        # Support vecotor machine classification 
        tune_svm_classification(X_train, y_train_cat, class_weights=class_weights,outdir=model_dir)
        # FNN classifier
        tune_FNN(X_train, y_train_cat, task='classifier', class_weights=class_weights,outdir=model_dir)
        # Randomforest regression
        tune_rf_regression(X_train, y_train,outdir=model_dir)
        # FFN regression
        tune_FNN(X_train, y_train, task='regression',outdir=model_dir)

    
    # ----------------- Evaluate ----------------- #
    
    if evaluate_model:
        # Evaluate randomforest classification
        rfc_gs = load(f"{model_dir}/rfc_results.joblib")
        evaluate(rfc_gs, X_test, y_test_cat, label='rfc', task='classifier')
     
        # Evaluate SVM classification
        svm_gs = load(f"{model_dir}/svm_results.joblib")
        evaluate(svm_gs, X_test, y_test_cat, label='svm', task='classifier')
        
        # Evaluate FNN classification
        fnn_cf_gs = load(f"{model_dir}/fnn_clf_results.joblib")
        evaluate(fnn_cf_gs, X_test, y_test_cat, label='fnn_class', task='classifier')
        
        # Evaluate randomforest regression
        rfr_gs = load(f"{model_dir}/rfr_results.joblib")
        evaluate(rfr_gs, X_test, y_test, label='rfr', task='regression')
        
        # Evaluate FNN regression
        fnn_reg_gs = load(f"{model_dir}/fnn_reg_results.joblib")
        evaluate(fnn_reg_gs, X_test, y_test, label='fnn_reg', task='regression')