from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Dict

def _avg_effect(rng) -> float:
    if isinstance(rng, (list, tuple)) and len(rng) >= 2:
        return float((float(rng[0]) + float(rng[1]))/2.0)
    try:
        return float(rng)
    except Exception:
        return 0.0

def build_effect_curve(scenarios: List[Dict], horizon: int) -> np.ndarray:
    """
    Returns multiplicative curve of shape (horizon,).
    Each scenario contributes multiplicatively over [lag, lag+duration).
    """
    curve = np.ones(horizon, dtype=float)
    for s in scenarios or []:
        eff = _avg_effect(s.get("effect_pct_range", [0.0, 0.0]))
        lag = int(s.get("lag_days", 0))
        dur = int(s.get("duration_days", horizon))
        start = max(0, lag); end = min(horizon, lag + max(0, dur))
        if start < end:
            curve[start:end] *= (1.0 + eff)
    return curve

def apply_on_forecast(point: np.ndarray, lo: np.ndarray | None, hi: np.ndarray | None, curve: np.ndarray):
    """
    Apply multiplicative curve to forecast arrays. Returns same-shape arrays.
    """
    p2 = point * curve
    l2 = lo * curve if lo is not None else None
    h2 = hi * curve if hi is not None else None
    return p2, l2, h2
