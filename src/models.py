"""Models, settings grids and year-based folds (same as notebooks/04_final_experiments.ipynb)."""
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor

# Expanding-window folds: train on earlier years, validate on the next year (never random)
FOLD_YEARS = [([2011], 2012), ([2011, 2012], 2013), ([2011, 2012, 2013], 2014)]


def year_folds(dev):
    """(train indices, validation indices) for each fold; dev holds 2011-2014 with a 0..n-1 index."""
    folds = []
    for train_years, val_year in FOLD_YEARS:
        folds.append((dev.index[dev['year'].isin(train_years)].values,
                      dev.index[dev['year'] == val_year].values))
    return folds


def log_target(model):
    """Train on log(1 + CO) but predict CO in mg/m3."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


# model name -> (model, grid of settings tried with GridSearchCV)
MODELS = {
    'Linear Regression': (make_pipeline(StandardScaler(), LinearRegression()), {}),
    'Ridge': (make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': [0.01, 0.1, 1, 10, 100, 1000]}),
    'Decision Tree': (DecisionTreeRegressor(random_state=42),
                      {'max_depth': [4, 6, 8, 12], 'min_samples_leaf': [5, 20, 50, 100]}),
    'Random Forest': (RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42),
                      {'max_features': [0.5, 1.0], 'min_samples_leaf': [5, 20, 50]}),
    'XGBoost': (XGBRegressor(subsample=0.8, n_jobs=-1, random_state=42),
                {'n_estimators': [100, 200, 500], 'learning_rate': [0.01, 0.03, 0.1], 'max_depth': [3, 5, 7]}),
}


def make_model(name, is_log=False, params=None):
    """A fresh copy of a model, with the log target if needed and with the given settings."""
    model = clone(MODELS[name][0])
    if is_log:
        model = log_target(model)
    if params:
        model.set_params(**params)
    return model


# Final models, chosen in notebooks/04_final_experiments.ipynb (lowest mean RMSE over the three year folds)
FINAL_MODELS = {
    'NOX': {'model': 'XGBoost', 'log': False, 'features': 'raw9',
            'params': {'learning_rate': 0.01, 'max_depth': 7, 'n_estimators': 500}},
    'CO': {'model': 'Random Forest', 'log': False, 'features': 'raw9',
           'params': {'max_features': 1.0, 'min_samples_leaf': 20}},
}
