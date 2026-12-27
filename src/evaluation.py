"""Metrics and helpers for the time-aware evaluation (same as notebooks 03 and 04)."""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def scores(y_true, pred):
    """RMSE (main metric), MAE, R2 and the mean error (bias = predicted - actual), all in mg/m3."""
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    return {'RMSE': mean_squared_error(y_true, pred) ** 0.5,
            'MAE': mean_absolute_error(y_true, pred),
            'R2': r2_score(y_true, pred),
            'Bias': float(np.mean(pred - y_true))}


def recalibrate(pred, y_true, share=0.10):
    """Measure the mean error on the first part of a new year and subtract it from the rest.

    Returns the bias, the true values and the corrected predictions of the remaining part.
    """
    pred = np.asarray(pred)
    y_true = np.asarray(y_true)
    n_cal = int(len(pred) * share)
    bias = float(np.mean(pred[:n_cal] - y_true[:n_cal]))
    return bias, y_true[n_cal:], pred[n_cal:] - bias
