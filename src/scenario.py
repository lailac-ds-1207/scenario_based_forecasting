from __future__ import annotations
from typing import List, Dict
import numpy as np

def domain_profile(prompt: str) -> dict:
    lower = prompt.lower()
    horizon = 8 if "8" in lower else 14
    return {
        "region": "KR" if "kr" in lower or "korea" in lower else "global",
        "horizon": horizon,
        "category": "appliance" if "fridge" in lower or "appliance" in lower else "general",
    }

def generate_queries(profile: dict) -> list[str]:
    base = ["demand driver", "weather impact", "promotion plan", "price change"]
    if profile["region"] == "KR":
        base += ["폭염", "할인 행사", "무이자 할부"]
    return base

def rank_evidence(docs: List[dict]) -> List[dict]:
    ranked = []
    for d in docs:
        rec_w = 1.0 / (1.0 + d.get("recency_days", 7)/7.0)
        score = d.get("confidence", 0.5) * rec_w
        d2 = dict(d)
        d2["score"] = score
        ranked.append(d2)
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked

def synthesize_scenarios(evidences: List[dict]) -> List[dict]:
    scenarios = []
    for e in evidences[:3]:
        if "heat" in e["title"].lower() or "폭염" in e.get("note",""):
            scenarios.append({
                "id": "scn_heat",
                "assumption": "Heat wave increases cooling appliance demand",
                "effect_pct_range": (0.10, 0.25),
                "lag_days": 7,
                "duration_days": 21,
                "covariates": ["heat_days"],
                "evidence": [e]
            })
        elif "installment" in e["title"].lower() or "무이자" in e.get("note",""):
            scenarios.append({
                "id": "scn_installment",
                "assumption": "No-interest installment boosts conversion",
                "effect_pct_range": (0.05, 0.12),
                "lag_days": 0,
                "duration_days": 30,
                "covariates": ["promo_flag"],
                "evidence": [e]
            })
        else:
            scenarios.append({
                "id": "scn_generic",
                "assumption": "Generic demand uptick",
                "effect_pct_range": (0.02, 0.05),
                "lag_days": 0,
                "duration_days": 14,
                "covariates": [],
                "evidence": [e]
            })
    return scenarios

def alignment_score(y_hist, scenarios: List[dict]) -> dict:
    scores = {}
    for s in scenarios:
        lag_ok = 1.0 if s["lag_days"] <= 7 else 0.6
        width = s["effect_pct_range"][1] - s["effect_pct_range"][0]
        width_penalty = np.clip(1.0 - width, 0.5, 1.0)
        scores[s["id"]] = round(lag_ok * width_penalty, 3)
    return scores
