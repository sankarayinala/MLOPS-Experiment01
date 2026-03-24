from scipy.stats import randint,uniform

LIGHTGM_PARAMS = {
    'n_estimators': randint(50, 300),
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'num_leaves': randint(20, 150),
    'max_depth': randint(-1, 15),
    'min_child_samples': randint(10, 100),
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_alpha': [0.0, 0.1, 1.0],
    'reg_lambda': [0.0, 0.1, 1.0],
}

RANDOM_SEARCH_PARMS = {
    'n_iter': 30,
    'cv': 5,
    'n_jobs': -1,
    'verbose': 2,
    'random_state': 42,
    'scoring': 'f1'
}