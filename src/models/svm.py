from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from models.param  import param_grid

from sklearn.metrics import make_scorer, f1_score

from joblib import dump

def tune_svm_classification(X_train, y_train_cat, class_weights = {0:1, 1:1}, outdir = '../output/grid_search'):
    """
    Perform grid search for an SVM classifier and save results to a file.
    """
    
    # Set output file
    output_file= f"{outdir}/svm_results.joblib"

    # Initialise SVM
    svm_cf = SVC(random_state=42, class_weight=class_weights)
    
     # Set up scoring 
    scorer = make_scorer(f1_score) # balanced precision and recall. Potentially change later.

    # Set up grid search
    grid_search = GridSearchCV(
        estimator=svm_cf,
        param_grid=param_grid['SVM_classifier'],
        cv=5,
        scoring=scorer,
        n_jobs=-1, # use all processsors
        verbose=1
    )

    # Perform the grid search 
    grid_search.fit(X_train, y_train_cat) 
    
    # Save the fitted GridSearchCV
    dump(grid_search, output_file)
    print(f"SVM grid search results saved to {output_file}")

