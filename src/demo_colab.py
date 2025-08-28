from __future__ import annotations
import argparse, json
import pandas as pd
from src.connectors import TimeseriesConnector
from src.scenario import domain_profile, generate_queries, rank_evidence, synthesize_scenarios, alignment_score
from src.forecast import forecast_dispatch
from src.conformal import conformal_calibrate, conformal_predict
import numpy as np

def main(series_id: str, horizon: int, csv_path: str, strategy: str = 'ma'):
    # 1) Load data
    ts = TimeseriesConnector(csv_path)
    df = ts.read(series_id)
    assert not df.empty, f"No data for series_id={series_id}"
    print(f"[Data] {series_id} rows={len(df)} span={df['ds'].min().date()}~{df['ds'].max().date()}")

    # 2) Scenario discovery (mock search + synthesis)
    prompt = f"KR appliance {series_id} {horizon}"
    profile = domain_profile(prompt)
    queries = generate_queries(profile)
    from src.connectors import SearchClient
    evidences = SearchClient().search(queries, k=5)
    ranked = rank_evidence(evidences)
    scenarios = synthesize_scenarios(ranked)
    align = alignment_score(df['y'], scenarios)

    print("\n[Scenarios]")
    for s in scenarios:
        print(f"- {s['id']}: {s['assumption']} | effect={s['effect_pct_range']} lag={s['lag_days']}d score={align.get(s['id'])}")

    # 3) Forecast (strategy dispatcher)
    fc = forecast_dispatch(df, horizon=horizon, strategy=strategy)
    point = np.array(fc["point"], float)

    # 4) Conformal (calibrate on last 28 days vs MA baseline)
    y_val = df["y"].to_numpy()[-28:]
    yhat_val = pd.Series(df["y"]).rolling(14, min_periods=1).mean().to_numpy()[-28:]
    ch = conformal_calibrate(y_val, yhat_val, alpha=0.2)
    lo_c, hi_c = conformal_predict(point, ch)

    coverage80 = float(((y_val >= yhat_val - ch.q) & (y_val <= yhat_val + ch.q)).mean())

    out = {
        "series_id": series_id,
        "horizon": horizon,
        "strategy": strategy,
        "scenarios": scenarios,
        "alignment": align,
        "forecast": fc,
        "conformal": {"q": ch.q, "lo": lo_c.tolist(), "hi": hi_c.tolist()},
        "metrics": {"coverage80": coverage80}
    }
    print("\n[Summary]")
    print(json.dumps({"coverage80": coverage80, "conformal_q": ch.q}, indent=2))
    with open("demo_output.json","w",encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSaved demo_output.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series_id", type=str, default="demo:fridge")
    ap.add_argument("--horizon", type=int, default=14)
    ap.add_argument("--csv_path", type=str, default="./data/sample_timeseries.csv")
    ap.add_argument("--strategy", type=str, default="ma")
    args = ap.parse_args()
    main(args.series_id, args.horizon, args.csv_path, args.strategy)
