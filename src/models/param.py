param_grid = {
    "RF_regression": {
        'n_estimators': [10*i for i in range(1,4)],
        'max_features': ["sqrt", "log2", None],
        'max_depth': [None, 10, 50],
        'min_samples_split': [2*i for i in range(1,5)],
        'min_samples_leaf': [i for i in range(1,5)],
        'bootstrap': [True, False]
    },
    "RF_classifier": {
        'n_estimators': [10*i for i in range(10,15)],
        'max_features': ["sqrt", "log2", None],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2*i for i in range(1,5)],
        'min_samples_leaf': [i for i in range(1,4)],
        'bootstrap': [True, False]
    },
    "SVM_classifier": {
        'C': [0.01, 0.1, 10],
        'kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
        'degree': [i for i in range(1,4)],
        'gamma': ['scale','auto']
    },
     "FNN_classifier" : {
        'model__hidden_layer': [(64,), (64,32), (32,16),(32,16,8)],
        'model__learning_rate': [0.001, 0.005],
        'batch_size': [32],
        'epochs': [50, 100]
        },
    "FNN_regression": {
        'model__hidden_layer': [(64,), (64,32), (32,16),(32,16,8)],
        'model__learning_rate': [0.001, 0.005],
        'batch_size': [32],
        'epochs': [50, 100]
        }
}