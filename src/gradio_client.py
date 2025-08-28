import os, json, gradio as gr
from src.agent import run_agent

def run(base_url, api_key, series_id, horizon):
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key or "EMPTY"
    out = run_agent(series_id=series_id, horizon=int(horizon), model_id="K-intelligence/Midm-2.0-Base-Instruct")
    return json.dumps(out, ensure_ascii=False, indent=2)

demo = gr.Interface(fn=run,
    inputs=[gr.Textbox(label="OPENAI_BASE_URL"), gr.Textbox(label="OPENAI_API_KEY", value="EMPTY"),
            gr.Textbox(label="series_id", value="demo:fridge"), gr.Number(label="horizon", value=14)],
    outputs=gr.Code(label="Agent Output (JSON)"),
    title="Agentic Forecast (vLLM client)")
if __name__ == "__main__":
    demo.launch()
