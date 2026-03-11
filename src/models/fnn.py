import os

import pandas as pd
import numpy as np
import tensorflow

# Tensor Flow libraries
from tensorflow.keras import Input

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from tensorflow.keras.optimizers import Adam

# SkLearn
from scikeras.wrappers import KerasClassifier, KerasRegressor
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import make_scorer
from sklearn.metrics import mean_squared_error, f1_score

from models.param  import param_grid

from joblib import dump

# Set seed
np.random.seed(42) # NumPy
tensorflow.random.set_seed(42) # TensorFlow

def build_clf_model(hidden_layer = (10,), learning_rate = 0.001,  input_dim = 1):
    '''Build FNN for binary classification'''
    model = Sequential()
    # Input layer
    model.add(Input(shape=(input_dim,)))
    
    # Hidden layers
    for neurons in hidden_layer:
        model.add(Dense(neurons, activation='relu'))
        
    # Output layer
    model.add(Dense(1, activation='sigmoid'))
    
    # Compile model
    model.compile(
        loss='binary_crossentropy',
        optimizer= Adam(learning_rate=learning_rate),
        metrics=['accuracy']
    )

    return model
    
def build_reg_model(hidden_layer = (10,), learning_rate = 0.001,  input_dim = 1):
    '''Build FNN for regression'''
    model = Sequential()
    # Input layer
    model.add(Input(shape=(input_dim,)))

    # Hidden layers
    for neurons in hidden_layer:
        model.add(Dense(neurons, activation='relu'))
        
    # Output layer
    model.add(Dense(1, activation="linear"))

    # Compile model
    model.compile(
        loss='mse',
        optimizer= Adam(learning_rate=learning_rate),
        metrics=['mae']
    )

    return model

def tune_FNN(X_train, y_train, task = 'classifier', class_weights = {0:1, 1:1}, outdir = '../output/grid_search'):
    '''Performs a gridsearch over parameter grid'''
    
    # Variables from data
    n_features = X_train.shape[1]
    
    if task == 'classifier':
        output_file = f"{outdir}/fnn_clf_results.joblib"

        # Wrapper 
        wrapper = KerasClassifier(model = build_clf_model, 
                                     hidden_layer=(10,),   
                                     learning_rate=0.001,
                                     input_dim =  n_features,
                                     verbose = 0,
                                     random_state=42)
        # Set up scoring 
        scorer = make_scorer(f1_score, average='macro', zero_division=0)
        
        # Import parameter grid
        grid = param_grid['FNN_classifier']
        
        
    elif task == 'regression':
        output_file = f"{outdir}/fnn_reg_results.joblib"

        # Wrapper 
        wrapper = KerasRegressor(model = build_reg_model, 
                                     hidden_layer=(10,),   
                                     learning_rate=0.001,
                                     input_dim =  n_features,
                                     verbose = 0,
                                     random_state=42)
        # Set up scoring 
        scorer = make_scorer(mean_squared_error, greater_is_better=False)
        
        # Import parameter grid
        grid = param_grid['FNN_regression']
        
    # Grid search
    grid_search = GridSearchCV(
        estimator=wrapper,
        param_grid=grid,
        cv=3,
        scoring=scorer,  
        n_jobs=4,
        verbose=0
    )
    
    # Run grid search 
    if task == 'classifier':
        grid_search.fit(X_train, y_train, **{"class_weight":class_weights}) 
    elif task == 'regression':
        grid_search.fit(X_train, y_train) 
    
    # Save the fitted GridSearchCV
    dump(grid_search, output_file)
    print(f"FNN grid search results saved to {output_file}")

        
        

    