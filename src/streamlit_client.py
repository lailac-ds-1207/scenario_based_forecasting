import os, json, numpy as np, pandas as pd, streamlit as st
from src.agent import run_agent
st.set_page_config(page_title="Agentic Forecast (vLLM client)", layout="wide")
st.title("🧠 Agentic Scenario → Forecast")
with st.sidebar:
    base = st.text_input("OPENAI_BASE_URL (https://....ngrok-free.app/v1)", value=os.environ.get("OPENAI_BASE_URL",""))
    key = st.text_input("OPENAI_API_KEY", value=os.environ.get("OPENAI_API_KEY","EMPTY"))
    series_id = st.text_input("series_id", "demo:fridge")
    horizon = st.number_input("horizon", 7, 60, 14, 1)
    strategy = st.selectbox("strategy", ["ma","lightgbm","prophet","tide"], index=0)
    run_btn = st.button("Run")
    re_btn = st.button("Re-forecast with selected")

if run_btn:
    os.environ["OPENAI_BASE_URL"] = base
    os.environ["OPENAI_API_KEY"] = key
    out = run_agent(series_id=series_id, horizon=int(horizon), model_id="K-intelligence/Midm-2.0-Base-Instruct")
    st.session_state['out'] = out

out = st.session_state.get('out')
if out:
    st.subheader("Final")
    st.json(out.get("final", {}))
    st.subheader("State Keys")
    st.write(list(out.get("state", {}).keys()))
    fc = out.get("state",{}).get("forecast.run")
    if fc:
        import matplotlib.pyplot as plt
        point = np.array(fc["point"]); lo=np.array(fc["lo"]); hi=np.array(fc["hi"])
        fig = plt.figure()
        plt.plot(point, label="point"); plt.fill_between(range(len(point)), lo, hi, alpha=0.2, label="boot band"); plt.legend()
        st.pyplot(fig)

import io
st.markdown("---")
st.subheader("Scenario Review & Export")
if 'out' not in st.session_state:
    st.session_state['out'] = None

def _as_csv(point, lo, hi):
    import pandas as pd, io
    df = pd.DataFrame({"t": range(1, len(point)+1), "point": point, "lo": lo, "hi": hi})
    bio = io.BytesIO()
    df.to_csv(bio, index=False)
    return bio.getvalue()

if out:
    scenarios = out.get("state",{}).get("agents.debate.run") or out.get("state",{}).get("scenario.suggest")
    selected = []
    if isinstance(scenarios, list) and scenarios:
        st.write("**Scenarios generated (select to highlight):**")
        for s in scenarios:
            key = s.get("id", s.get("assumption","NA"))
            if st.checkbox(f"{key} | {s.get('assumption','')}", value=True, key=key):
                selected.append(key)
    if fc:
        point, lo, hi = fc["point"], fc["lo"], fc["hi"]
        st.download_button("⬇️ Download forecast CSV", data=_as_csv(point, lo, hi), file_name="forecast.csv", mime="text/csv")


from src.scenario_effects import build_effect_curve, apply_on_forecast

if 'adjusted' not in st.session_state:
    st.session_state['adjusted'] = None

if re_btn and 'out' in st.session_state and st.session_state['out']:
    out = st.session_state['out']
    scenarios = out.get("state",{}).get("agents.debate.run") or out.get("state",{}).get("scenario.suggest") or []
    chosen = []
    for s in scenarios:
        key = s.get("id", s.get("assumption","NA"))
        # Look up the checkbox state by key
        if st.session_state.get(key, False):
            chosen.append(s)
    fc = out.get("state",{}).get("forecast.run")
    if fc:
        point = np.array(fc["point"], float); lo = np.array(fc["lo"], float); hi = np.array(fc["hi"], float)
        curve = build_effect_curve(chosen, len(point))
        p2, l2, h2 = apply_on_forecast(point, lo, hi, curve)
        st.session_state['adjusted'] = {"point": p2.tolist(), "lo": l2.tolist(), "hi": h2.tolist(), "curve": curve.tolist()}

adj = st.session_state.get('adjusted')
if adj:
    st.subheader("Adjusted Forecast (selected scenarios)")
    import matplotlib.pyplot as plt
    p2 = np.array(adj["point"]); l2=np.array(adj["lo"]); h2=np.array(adj["hi"]);
    fig = plt.figure()
    plt.plot(p2, label="point*curve"); plt.fill_between(range(len(p2)), l2, h2, alpha=0.2, label="band*curve"); plt.legend()
    st.pyplot(fig)

    import io
    def _as_csv2(point, lo, hi):
        import pandas as pd, io
        df = pd.DataFrame({"t": range(1, len(point)+1), "point_adj": point, "lo_adj": lo, "hi_adj": hi})
        bio = io.BytesIO(); df.to_csv(bio, index=False); return bio.getvalue()
    st.download_button("⬇️ Download adjusted forecast CSV", data=_as_csv2(adj["point"], adj["lo"], adj["hi"]), file_name="forecast_adjusted.csv", mime="text/csv")
