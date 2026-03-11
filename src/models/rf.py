from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from models.param import param_grid

from sklearn.metrics import make_scorer, f1_score

from joblib import dump


def tune_rf_regression(X_train, y_train, outdir = '../output/grid_search'):
    # Set output file
    output_file=f"{outdir}/rfr_results.joblib"
    
    # Initialise 
    forest = RandomForestRegressor(random_state=42)

    # Set up grid search 
    grid_search = GridSearchCV(
        estimator=forest,
        param_grid=param_grid['RF_regression'],
        cv=5,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1, # use all processsors
        verbose=1
    )

    # Run grid search 
    grid_search.fit(X_train, y_train) 
    
    # Save the fitted GridSearchCV
    dump(grid_search, output_file)
    print(f"RF Regression grid search results saved to {output_file}")



def tune_rf_classification(X_train, y_train_cat, class_weights = {0:1, 1:1}, outdir = '../output/grid_seach'):
    
    # Set output file
    output_file=f"{outdir}/rfc_results.joblib"
    
    # Initialise
    forest_cf = RandomForestClassifier(random_state=42)
    
    # Set up scoring 
    scorer = make_scorer(f1_score) # balanced precision and recall. Potentially change later.

    # Set up grid search
    grid_search = GridSearchCV(
        estimator=forest_cf,
        param_grid=param_grid['RF_classifier'],
        cv=5,
        scoring=scorer,
        n_jobs=-1, # use all processsors
        verbose=1
    )

    # Run grid search 
    grid_search.fit(X_train, y_train_cat) 
    
    # Save the fitted GridSearchCV
    dump(grid_search, output_file)
    print(f"RF Classifier grid search results saved to {output_file}")

