from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple

def moving_average_forecast(y: np.ndarray, horizon: int, window: int = 14) -> np.ndarray:
    window = min(window, len(y))
    base = np.convolve(y, np.ones(window)/window, mode="valid")
    last = base[-1] if len(base) else y.mean()
    return np.full(horizon, last, dtype=float)

def residual_bootstrap_intervals(y: np.ndarray, yhat_hist: np.ndarray, horizon: int,
                                 n_boot: int = 200, q_lo: float = 0.05, q_hi: float = 0.95) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    res = y[-len(yhat_hist):] - yhat_hist
    if len(res) < 5:
        res = y - y.mean()
    lo, mid, hi = [], [], []
    for _ in range(n_boot):
        res_samp = np.random.choice(res, size=horizon, replace=True)
        base = np.full(horizon, yhat_hist[-1] if len(yhat_hist) else y.mean())
        sim = base + res_samp
        lo.append(sim); mid.append(base); hi.append(sim)
    lo = np.quantile(np.vstack(lo), q_lo, axis=0)
    mid = np.median(np.vstack(mid), axis=0)
    hi = np.quantile(np.vstack(hi), q_hi, axis=0)
    return lo, mid, hi

def dual_interval_forecast(df: pd.DataFrame, horizon: int, window: int = 14) -> dict:
    y = df["y"].to_numpy(dtype=float)
    yhat_point = moving_average_forecast(y, horizon, window)
    ma_hist = pd.Series(y).rolling(window, min_periods=1).mean().to_numpy()
    lo_b, mid_b, hi_b = residual_bootstrap_intervals(y, ma_hist, horizon)
    return {"point": yhat_point.tolist(), "lo": lo_b.tolist(), "hi": hi_b.tolist()}

# --- Extended dispatcher (LightGBM option) ---
def _make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["dow"] = df["ds"].dt.dayofweek
    df["dom"] = df["ds"].dt.day
    df["month"] = df["ds"].dt.month
    s = df["y"].astype(float)
    df["lag_7"] = s.shift(7)
    df["lag_14"] = s.shift(14)
    df["roll7"] = s.rolling(7, min_periods=1).mean()
    df["roll14"] = s.rolling(14, min_periods=1).mean()
    return df

class _LGBMHandle:
    def __init__(self, booster, feat_cols):
        self.booster = booster
        self.feat_cols = feat_cols

def fit_lightgbm(df: pd.DataFrame):
    try:
        import lightgbm as lgb
    except Exception as e:
        raise ImportError("lightgbm is not installed") from e
    df = _make_features(df)
    y = df["y"].astype(float).values
    feat_cols = [c for c in df.columns if c not in ("unique_id","ds","y")]
    X = df[feat_cols].values
    n = len(df)
    if n < 30:
        train_idx = list(range(n)); valid_idx = []
    else:
        split = int(n*0.85)
        train_idx = list(range(split)); valid_idx = list(range(split, n))
    train = lgb.Dataset(X[train_idx], label=y[train_idx])
    valid = lgb.Dataset(X[valid_idx], label=y[valid_idx]) if valid_idx else None
    params = dict(objective="regression", metric="l2", learning_rate=0.1, num_leaves=31, min_data_in_leaf=10)
    booster = lgb.train(params, train, num_boost_round=200, valid_sets=[valid] if valid else None, verbose_eval=False)
    return _LGBMHandle(booster, feat_cols)

def predict_lightgbm(handle, df_hist: pd.DataFrame, horizon: int, X_future: pd.DataFrame | None=None) -> np.ndarray:
    hist = _make_features(df_hist.copy())
    last = hist.iloc[-1:].copy()
    preds = []
    cur = last.copy()
    for _ in range(horizon):
        cur = cur.copy()
        next_ds = (pd.to_datetime(cur["ds"].values[0]) + pd.Timedelta(days=1))
        cur["ds"] = next_ds
        cur["dow"] = next_ds.dayofweek; cur["dom"] = next_ds.day; cur["month"] = next_ds.month
        y_last = preds[-1] if preds else hist["y"].iloc[-1]
        cur["lag_7"] = hist["y"].iloc[-7] if len(hist) >= 7 else y_last
        cur["lag_14"] = hist["y"].iloc[-14] if len(hist) >= 14 else y_last
        cur["roll7"] = pd.Series(list(hist["y"].values[-6:]) + [y_last]).rolling(7, min_periods=1).mean().iloc[-1]
        cur["roll14"] = pd.Series(list(hist["y"].values[-13:]) + [y_last]).rolling(14, min_periods=1).mean().iloc[-1]
        if X_future is not None and "ds" in X_future.columns:
            row = X_future[X_future["ds"] == next_ds]
            if not row.empty:
                for c in X_future.columns:
                    if c not in ("ds","unique_id"):
                        cur[c] = row.iloc[0][c]
        feat_cols = handle.feat_cols
        X = cur[feat_cols].reindex(columns=feat_cols, fill_value=0).values
        yhat = float(handle.booster.predict(X)[0])
        preds.append(yhat)
        new_row = cur.copy(); new_row["y"] = yhat
        hist = pd.concat([hist, new_row], ignore_index=True)
    return np.array(preds, dtype=float)

def forecast_dispatch(df: pd.DataFrame, horizon: int, strategy: str = "ma", X_future: pd.DataFrame | None=None) -> dict:
    strategy = (strategy or "ma").lower()
    if strategy == "ma":
        return dual_interval_forecast(df, horizon=horizon, window=14)
    elif strategy == "lightgbm":
        try:
            handle = fit_lightgbm(df)
            point = predict_lightgbm(handle, df, horizon, X_future=X_future)
            ma_hist = pd.Series(df["y"]).rolling(14, min_periods=1).mean().to_numpy()
            lo_b, _, hi_b = residual_bootstrap_intervals(df["y"].to_numpy(), ma_hist, horizon)
            return {"point": point.tolist(), "lo": lo_b.tolist(), "hi": hi_b.tolist()}
        except Exception:
            return dual_interval_forecast(df, horizon=horizon, window=14)
    else:
        return dual_interval_forecast(df, horizon=horizon, window=14)


# === Optional Prophet strategy ===
def fit_prophet(df: pd.DataFrame):
    try:
        from prophet import Prophet
    except Exception as e:
        raise ImportError("prophet is not installed") from e
    m = Prophet(daily_seasonality=True, yearly_seasonality=True, weekly_seasonality=True, interval_width=0.9)
    d = df[["ds","y"]].copy()
    d["ds"] = pd.to_datetime(d["ds"])
    m.fit(d)
    return m

def predict_prophet(model, horizon: int) -> dict:
    import pandas as pd
    future = model.make_future_dataframe(periods=horizon, freq="D", include_history=False)
    fcst = model.predict(future)
    point = fcst["yhat"].to_numpy()
    # Use Prophet's 90% band as a proxy (you can narrow later)
    lo = fcst.get("yhat_lower", pd.Series(point*0.95)).to_numpy()
    hi = fcst.get("yhat_upper", pd.Series(point*1.05)).to_numpy()
    return {"point": point.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}

# === Optional TiDE strategy via neuralforecast (heavy) ===
def fit_tide(df: pd.DataFrame):
    try:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import TiDE
        from neuralforecast.utils import AirPassengersDF  # sanity import
        import torch
    except Exception as e:
        raise ImportError("neuralforecast/torch not installed") from e
    # neuralforecast expects columns: unique_id, ds, y
    nf_df = df[["unique_id","ds","y"]].copy()
    nf = NeuralForecast(models=[TiDE(max_steps=200, input_size=14, h=7)], freq='D')
    nf.fit(nf_df)
    return nf

def predict_tide(nf_model, df_hist: pd.DataFrame, horizon: int) -> dict:
    last_ds = pd.to_datetime(df_hist["ds"]).max()
    future = pd.date_range(last_ds + pd.Timedelta(days=1), periods=horizon, freq="D")
    uid = df_hist["unique_id"].iloc[0]
    fut_df = pd.DataFrame({"unique_id": uid, "ds": future})
    fc = nf_model.predict(fut_df).sort_values(["ds"])
    point = fc["TiDE"].to_numpy()
    # crude band: +/- 5% of point
    lo = point * 0.95; hi = point * 1.05
    return {"point": point.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
