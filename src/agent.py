from __future__ import annotations
import argparse, os, json, re, sys
import numpy as np
import pandas as pd

from src.connectors import TimeseriesConnector, SearchClient
from src.scenario import domain_profile, generate_queries, rank_evidence, synthesize_scenarios, alignment_score
from src.forecast import dual_interval_forecast, forecast_dispatch
from src.conformal import conformal_calibrate, conformal_predict
from src.nudge import decide_nudge
from src.agents.debate import run_debate
from src.llm_clients import OpenAIClient, TransformersClient

def load_llm(model_id: str = "K-intelligence/Midm-2.0-Base-Instruct"):
    """
    Load LLM: OpenAI-compatible (vLLM) -> transformers -> mock
    """
    if os.environ.get("USE_MOCK","0") == "1":
        return None, "mock"
    try:
        if os.environ.get("OPENAI_BASE_URL"):
            client = OpenAIClient(model_id)
            return client, "openai"
    except Exception as e:
        print("[Agent] OpenAI-compatible init failed:", e, file=sys.stderr)
    try:
        client = TransformersClient(model_id)
        return client, "hf"
    except Exception as e:
        print("[Agent] transformers not available; falling back to mock. Err:", e, file=sys.stderr)
        return None, "mock"

SYSTEM = """당신은 시계열 시나리오-예측 오케스트레이터입니다.
도구 목록과 시그니처는 다음과 같습니다:
- data.read(series_id, start=None, end=None)
- search.run(queries:list[str], k:int=5)
- agents.debate.run(evidences:list[dict], roles:list[str]|None=None, rounds:int=2, seeds:list[int]|None=None)
- scenario.suggest(evidences:list[dict])
- scenario.align(y_hist:list[float], scenarios:list[dict])
- forecast.run(df_dict:dict, horizon:int)
- conformal.calibrate(y_val:list[float], yhat_val:list[float], alpha:float=0.2)
- conformal.apply(point:list[float], q:float)
- nudge.evaluate(metrics:dict)

규칙:
1) 반드시 JSON으로만 응답합니다.
2) 툴이 필요하면 {"tool_call":{"name":"...", "args":{...}}} 형식으로 한 번에 한 호출만 반환합니다.
3) 최종 결론을 낼 때는 {"final": {...}} 로 요약을 반환합니다.
"""

def extract_json(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        raise ValueError("no JSON block")
    return json.loads(m.group(0))

def ask_llm(gen, user_content: str) -> dict:
    if gen is None:
        if "Tool '" in user_content:
            if "data.read" in user_content and "search.run" not in user_content:
                return {"tool_call": {"name":"search.run", "args":{"queries":["demand driver","weather impact","promotion plan"], "k":5}}}
            if "search.run" in user_content and "agents.debate.run" not in user_content:
                return {"tool_call": {"name":"agents.debate.run", "args":{"evidences":[]}}}
            if "agents.debate.run" in user_content and "scenario.suggest" not in user_content:
                return {"tool_call": {"name":"scenario.suggest", "args":{"evidences":[]}}}
            if "scenario.suggest" in user_content and "scenario.align" not in user_content:
                return {"tool_call": {"name":"scenario.align", "args":{"y_hist":[1.0], "scenarios":[]}}}
            if "scenario.align" in user_content and "forecast.run" not in user_content:
                return {"tool_call": {"name":"forecast.run", "args":{"df_dict":{}, "horizon":14}}}
            if "forecast.run" in user_content and "conformal.calibrate" not in user_content:
                return {"tool_call": {"name":"conformal.calibrate", "args":{"y_val":[0.0], "yhat_val":[0.0], "alpha":0.2}}}
            if "conformal.calibrate" in user_content and "conformal.apply" not in user_content:
                return {"tool_call": {"name":"conformal.apply", "args":{"point":[0.0], "q":1.0}}}
            if "conformal.apply" in user_content and "nudge.evaluate" not in user_content:
                return {"tool_call": {"name":"nudge.evaluate", "args":{"metrics":{"coverage80":0.8}}}}
            return {"final":{"note":"mock agent finished"}}
        else:
            return {"tool_call": {"name":"data.read", "args":{"series_id":"demo:fridge"}}}
    out = gen.generate(SYSTEM, user_content)
    return extract_json(out.strip())

TOOLS = {
  "data.read": lambda series_id, start=None, end=None: TimeseriesConnector("./data/sample_timeseries.csv").read(series_id,start,end).to_dict(orient="list"),
  "search.run": lambda queries, k=5: SearchClient().search(queries, k),
  "agents.debate.run": lambda evidences, roles=None, rounds=2, seeds=None: run_debate(evidences, roles, rounds, seeds),
  "scenario.suggest": lambda evidences: synthesize_scenarios(rank_evidence(evidences)),
  "scenario.align": lambda y_hist, scenarios: alignment_score(np.array(y_hist), scenarios),
  "forecast.run": lambda df_dict, horizon: dual_interval_forecast(pd.DataFrame(df_dict), horizon),
  "conformal.calibrate": lambda y_val, yhat_val, alpha=0.2: {"q": float(conformal_calibrate(np.array(y_val), np.array(yhat_val), alpha=alpha).q)},
  "conformal.apply": lambda point, q: (lambda lo, hi: {"lo": lo.tolist(), "hi": hi.tolist()})(*conformal_predict(np.array(point), type("H",(),{"q":q}))),
  "nudge.evaluate": lambda metrics: decide_nudge(metrics)
}

def run_agent(series_id: str, horizon: int, model_id: str, max_steps: int = 12):
    gen, mode = load_llm(model_id)
    state = {}
    user_goal = f"시리즈 '{series_id}'를 {horizon}일 예측. 외부 증거를 반영해 시나리오 생성 후 듀얼 인터벌(부트스트랩+컨포멀)로 결과와 액션을 제시해."
    msg = user_goal + " 첫 단계로 data.read를 호출하세요. 이어서 search.run 후 agents.debate.run을 호출하세요. JSON만 응답하세요."

    df = TimeseriesConnector("./data/sample_timeseries.csv").read(series_id)
    if df.empty:
        raise ValueError(f"No data for series_id={series_id}")
    y = df["y"].to_numpy(dtype=float)
    y_val = y[-28:] if len(y) >= 28 else y
    yhat_val = pd.Series(y).rolling(14, min_periods=1).mean().to_numpy()[-len(y_val):]

    for step in range(max_steps):
        try:
            data = ask_llm(gen, msg)
        except Exception as e:
            msg = "이전 응답이 JSON 파싱에 실패했습니다. JSON만! 직전 의도를 유지하고 다음 툴콜 또는 최종결론을 반환하세요."
            continue

        if "tool_call" in data:
            name = data["tool_call"]["name"]
            args = data["tool_call"].get("args", {})

            if name == "data.read":
                args.setdefault("series_id", series_id)
            if name == "forecast.run" and ("df_dict" not in args or not args["df_dict"]):
                args["df_dict"] = df.to_dict(orient="list")
                args.setdefault("horizon", horizon)
            if name == "scenario.align":
                if not args.get("y_hist"):
                    args["y_hist"] = y.tolist()
            if name == "conformal.calibrate":
                args.setdefault("y_val", y_val.tolist())
                args.setdefault("yhat_val", yhat_val.tolist())

            result = TOOLS[name](**args)
            state[name] = result
            snippet = json.dumps(result, ensure_ascii=False)[:2000]
            msg = f"Tool '{name}' result:\n{snippet}\n다음 단계 툴콜 또는 최종 결론을 JSON으로."

        elif "final" in data:
            return {"mode": mode, "state": state, "final": data["final"]}
        else:
            msg = "JSON만! 다음에 어떤 툴을 호출할지 tool_call로 보내."
    return {"mode": mode, "state": state, "final": {"note":"max steps reached"}}

def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series_id", type=str, default="demo:fridge")
    ap.add_argument("--horizon", type=int, default=14)
    ap.add_argument("--model_id", type=str, default="K-intelligence/Midm-2.0-Base-Instruct")
    ap.add_argument("--use_mock", action="store_true", help="Force mock agent (no transformers)")
    args = ap.parse_args()
    if args.use_mock:
        os.environ["USE_MOCK"] = "1"
    out = run_agent(args.series_id, args.horizon, args.model_id)
    with open("agent_output.json","w",encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"mode": out["mode"], "keys": list(out["state"].keys())}, ensure_ascii=False, indent=2))
    print("Saved agent_output.json")

if __name__ == "__main__":
    cli()
