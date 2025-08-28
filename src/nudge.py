from __future__ import annotations
def decide_nudge(metrics: dict, coverage_target: float = 0.8) -> dict:
    cov = metrics.get("coverage80", 0.0)
    psi = metrics.get("psi", 0.0)
    actions = []
    if cov < coverage_target:
        actions.append("Re-forecast with updated scenarios and tighten intervals")
    if psi > 0.2:
        actions.append("Schedule overnight re-training; input drift detected")
    if not actions:
        actions.append("No action required")
    return {"actions": actions}
