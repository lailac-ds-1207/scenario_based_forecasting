from __future__ import annotations
import os

class TransformersClient:
    def __init__(self, model_id: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, device_map="auto")
        self.pipe = pipeline("text-generation", model=mdl, tokenizer=tok, max_new_tokens=512, temperature=0.2)
    def generate(self, system: str, user: str) -> str:
        prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
        out = self.pipe(prompt)[0]["generated_text"]
        if "<|assistant|>" in out: out = out.split("<|assistant|>",1)[1]
        return out.strip()

class OpenAIClient:
    def __init__(self, model_id: str):
        base_url = os.environ.get("OPENAI_BASE_URL")
        api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        assert base_url, "OPENAI_BASE_URL not set"
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_id = model_id
    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(model=self.model_id,
            messages=[{"role":"system","content":system},{"role":"user","content":user}], temperature=0.2, max_tokens=512)
        return resp.choices[0].message.content or ""
