from __future__ import annotations
import subprocess, time
from pyngrok import ngrok

def launch(model_id: str = "K-intelligence/Midm-2.0-Base-Instruct", port: int = 8000, ngrok_authtoken: str = None, extra_args=None) -> str:
    if ngrok_authtoken:
        ngrok.set_auth_token(ngrok_authtoken)
    args = ["vllm", "serve", model_id, "--port", str(port), "--gpu-memory-utilization","0.92","--max-model-len","4096"]
    if extra_args:
        args += list(extra_args)
    subprocess.Popen(args)
    tunnel = ngrok.connect(port, "http")
    public = tunnel.public_url.rstrip("/")
    print("[vLLM] public url:", public)
    print("OpenAI base url:", public + "/v1")
    time.sleep(6)
    return public + "/v1"
