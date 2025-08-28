from __future__ import annotations
import numpy as np

class ConformalHandle:
    def __init__(self, q: float):
        self.q = q

def conformal_calibrate(y_val: np.ndarray, yhat_val: np.ndarray, alpha: float = 0.2) -> ConformalHandle:
    s = np.abs(y_val - yhat_val)
    q = float(np.quantile(s, 1 - alpha))
    return ConformalHandle(q=q)

def conformal_predict(point_forecast: np.ndarray, handle: ConformalHandle):
    return point_forecast - handle.q, point_forecast + handle.q
