# Agentic Scenario → Forecast Demo (Colab/Local, vLLM-ready)

모듈형 데모 스캐폴드: **Google Drive 업로드 → Colab Pro 실행** 또는 **Colab vLLM 서버 + 로컬 Streamlit/Gradio**로 접속.
- LLM(두뇌): Midm-2.0-Base-Instruct (OpenAI 호환 또는 transformers)
- 툴(팔/다리): 시나리오/예측/컨포멀/넛지 (정량 계산)

## 폴더
```
agentic_forecast_demo/
├─ config/
│   └─ config.yaml
├─ data/
│   ├─ sample_timeseries.csv
│   └─ sample_covariates.csv
├─ src/
│   ├─ connectors.py
│   ├─ scenario.py
│   ├─ forecast.py
│   ├─ conformal.py
│   ├─ nudge.py
│   ├─ agent.py
│   ├─ llm_clients.py
│   ├─ colab_server.py
│   ├─ streamlit_client.py
│   ├─ gradio_client.py
│   └─ agents/
│       └─ debate.py
└─ requirements.txt
└─ requirements_agent.txt
```

## 빠른 시작(Colab 단독)
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/agentic_forecast_demo
!pip -q install -r requirements.txt
!python -m src.demo_colab --series_id "demo:fridge" --horizon 14 --strategy ma
```

## vLLM+ngrok 서버(Colab) → 로컬 클라이언트 접속
```python
# Colab
!pip -q install vllm pyngrok
from src.colab_server import launch
BASE_URL = launch(model_id="K-intelligence/Midm-2.0-Base-Instruct", port=8000, ngrok_authtoken="YOUR_NGROK_AUTHTOKEN")
print("Use as OPENAI_BASE_URL:", BASE_URL)
```

```bash
# Local
pip install -r requirements.txt -r requirements_agent.txt
export OPENAI_BASE_URL="https://xxxx-8000.ngrok-free.app/v1"
export OPENAI_API_KEY="EMPTY"
# Streamlit
streamlit run src/streamlit_client.py
# Or Gradio
python -m src.gradio_client
```

## 새로 추가된 기능(E2E 확장)
- `CovariateConnector` + `merge_covariates` + 샘플 `sample_covariates.csv`
- `forecast_dispatch(..., strategy='ma'|'lightgbm')` (LightGBM 없으면 자동 MA로 폴백)
- `demo_colab.py --strategy` 플래그
- Streamlit: **시나리오 선택 UI** + **CSV 다운로드**
- Agent: JSON 파싱 실패 시 **강화된 복구 프롬프트**


### 🔌 Connectors (실사용 확장)
- `BigQueryConnector(project, credentials_json)` (선택) — `google-cloud-bigquery`, `pandas-gbq` 필요
- `RESTConnector(base_url, headers)` (선택) — `requests` 필요

### 🔮 Forecast 전략 추가
- `prophet` (옵션): `pip install prophet` 후 `--strategy prophet`
- `tide` (옵션): `pip install neuralforecast torch pytorch-lightning` 후 `--strategy tide`  
  (설치 무거움 → 미설치 시 자동 MA 폴백)

### 📈 Streamlit 리포캐스트
- 사이드바에서 전략 선택, 본문에서 **시나리오 체크** 후 **Re-forecast with selected** 클릭 →  
  선택 시나리오의 평균 효과/lag/duration을 곱셈 곡선으로 적용한 **조정 예측** 제공 및 CSV 다운로드.


### 🌐 검색 클라이언트
- 기본 `SearchClient`: Mock evidence
- `SerperSearchClient`: 실제 Google Search API (https://serper.dev).  
  환경변수 `SERPER_API_KEY` 필요, 결과는 `title/url/snippet` 기반 evidence 생성.


### 🔎 Real Web Search (Serper)
- 환경변수 `SERPER_API_KEY`가 설정되어 있으면, `SearchClient`가 자동으로 **Serper API**로 위임합니다.
- 설치: `pip install requests`
- 사용 예:
```bash
export SERPER_API_KEY="sk-xxxxxxxx"
python -m src.agent --use_mock   # (모형은 mock이지만 검색은 진짜 Serper 호출)
# 또는 vLLM 모드에서 Streamlit/Gradio 실행 시에도 동일하게 동작
```
