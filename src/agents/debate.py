from __future__ import annotations
import os, json, re, random
from typing import List, Dict, Optional, Any

def _load_llm(model_id: str):
    if os.environ.get("USE_MOCK","0") == "1":
        return None, "mock"
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, device_map="auto")
        gen = pipeline("text-generation", model=mdl, tokenizer=tok, max_new_tokens=256, temperature=0.3)
        return gen, "hf"
    except Exception as e:
        print("[Debate] LLM load failed, fallback to mock:", e)
        return None, "mock"

ROLE_CARDS = {
    "PromoPro": "당신은 판촉/프로모션 전문가입니다. 가격/할인/무이자 할부가 수요에 미치는 영향을 정량적으로 제안하세요.",
    "WeatherWise": "당신은 기상 수요 분석가입니다. 폭염/한파/강우 같은 날씨 요인이 수요에 미치는 영향을 정량적으로 제안하세요.",
    "PolicyGuru": "당신은 정책/규제 전문가입니다. 전기요금/보조금/규제 변화가 수요에 미치는 영향을 정량적으로 제안하세요.",
    "MacroScout": "당신은 거시경제 분석가입니다. 금리/경기심리/가계소득 추세가 수요에 미치는 영향을 정량적으로 제안하세요."
}

SYSTEM = "너는 시나리오 브레인스토밍 에이전트다. 항상 한국어로 간결하게, JSON 한 줄로 가정과 정량 범위를 제시하라."

def _propose_mock(role: str, evidence_note: str, seed: int) -> Dict[str, Any]:
    random.seed(seed)
    base = {
        "PromoPro": (0.04, 0.12, 0, 30, ["promo_flag"]),
        "WeatherWise": (0.10, 0.25, 7, 21, ["heat_days"]),
        "PolicyGuru": (0.03, 0.08, 14, 60, ["tariff_index"]),
        "MacroScout": (0.02, 0.05, 0, 45, ["macro_index"]),
    }.get(role, (0.02, 0.05, 0, 14, []))
    lo, hi, lag, dur, covs = base
    noise = (random.random()-0.5) * 0.02
    lo = max(0.0, round(lo + noise, 3))
    hi = round(hi + noise, 3)
    return {
        "assumption": f"{role}: {evidence_note[:60]}",
        "effect_pct_range": [lo, hi],
        "lag_days": lag,
        "duration_days": dur,
        "covariates": covs
    }

def _compress_round(scenarios: List[Dict[str,Any]], top_k: int = 4) -> List[Dict[str,Any]]:
    seen = set(); kept = []
    scenarios = sorted(scenarios, key=lambda s: (s["effect_pct_range"][1]-s["effect_pct_range"][0]))
    for s in scenarios:
        key = tuple(sorted(s.get("covariates", [])))
        if key in seen: 
            continue
        seen.add(key); kept.append(s)
        if len(kept) >= top_k: break
    return kept

def run_debate(evidences: List[Dict[str,Any]], roles: List[str] = None, rounds: int = 2, seeds: List[int] = None,
               model_id: str = "K-intelligence/Midm-2.0-Base-Instruct") -> List[dict]:
    roles = roles or ["PromoPro","WeatherWise","PolicyGuru","MacroScout"]
    seeds = seeds or [11,22,33,44]
    gen, mode = _load_llm(model_id)
    scenarios: List[Dict[str,Any]] = []
    notes = [e.get("note") or e.get("title","evidence") for e in evidences] if evidences else ["최근 폭염 전망","무이자 할부 공지"]

    for r in range(rounds):
        for i, role in enumerate(roles):
            seed = seeds[i % len(seeds)]
            note = notes[(r + i) % len(notes)]
            if gen is None: 
                prop = _propose_mock(role, note, seed)
            else:
                prompt = f"{SYSTEM}\n역할: {role}\n증거: {note}\n"
                try:
                    out = gen(prompt)[0]["generated_text"]
                    m = re.search(r"\{.*\}", out, flags=re.S)
                    prop = json.loads(m.group(0)) if m else _propose_mock(role, note, seed)
                except Exception:
                    prop = _propose_mock(role, note, seed)
            prop["role"] = role
            prop["evidence"] = [evidences[(r + i) % len(evidences)]] if evidences else []
            scenarios.append(prop)
        scenarios = _compress_round(scenarios, top_k=4)

    final = []
    for j, s in enumerate(scenarios, start=1):
        s = dict(s); s["id"] = f"deb_{j:03d}"; final.append(s)
    return final
