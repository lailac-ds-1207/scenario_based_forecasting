import pandas as pd
from pathlib import Path
from typing import Optional

class TimeseriesConnector:
    """
    Minimal CSV connector expecting columns: unique_id, ds, y
    """
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)

    def list_series(self) -> list[str]:
        df = pd.read_csv(self.csv_path)
        return sorted(df["unique_id"].unique().tolist())

    def read(self, series_id: str, start: Optional[str]=None, end: Optional[str]=None) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path, parse_dates=["ds"])
        df = df[df["unique_id"] == series_id].sort_values("ds").reset_index(drop=True)
        if start:
            df = df[df["ds"] >= pd.to_datetime(start)]
        if end:
            df = df[df["ds"] <= pd.to_datetime(end)]
        return df

class CovariateConnector:
    """
    Minimal covariate provider (demo).
    Expects CSV with columns: ds, [covariate cols...]
    Example columns: heat_days, promo_flag, price
    """
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)

    def read(self, start: Optional[str]=None, end: Optional[str]=None) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path, parse_dates=["ds"]).sort_values("ds")
        if start:
            df = df[df["ds"] >= pd.to_datetime(start)]
        if end:
            df = df[df["ds"] <= pd.to_datetime(end)]
        return df.reset_index(drop=True)

def merge_covariates(ts_df: pd.DataFrame, cov_df: pd.DataFrame) -> pd.DataFrame:
    cov_cols = [c for c in cov_df.columns if c not in ("ds","unique_id")]
    out = ts_df.merge(cov_df[["ds"] + cov_cols], on="ds", how="left")
    return out

class SearchClient:
    """
    Mock search client. Replace with real APIs and return evidences with fields:
    - title, url, recency_days, confidence, note
    """
    def __init__(self, sources_whitelist: list[str] | None = None):
        self.sources_whitelist = sources_whitelist or []

    def search(self, queries: list[str], k: int = 5) -> list[dict]:
        evidences = [
            {"title":"Heat wave advisory", "url":"https://kma.go.kr", "recency_days": 3, "confidence": 0.8,
             "note":"High temperature period expected in next 2 weeks"},
            {"title":"No-interest installment promo", "url":"https://retailer.example/promo", "recency_days": 1,
             "confidence": 0.6, "note":"Appliance 12-month no-interest plan announced"}
        ]
        return evidences[:k]


class BigQueryConnector:
    """
    Optional: Read time series or covariates from BigQuery.
    Requires: google-cloud-bigquery, pandas-gbq
    Example:
      bq = BigQueryConnector(project="my-proj", credentials_json="/path/key.json")
      df = bq.query("SELECT unique_id, ds, y FROM myds.table WHERE unique_id=@series_id", params={"series_id":"demo:fridge"})
    """
    def __init__(self, project: str, credentials_json: str | None = None):
        self.project = project
        self.credentials_json = credentials_json

    def query(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        try:
            import pandas_gbq
            from google.oauth2 import service_account
        except Exception as e:
            raise ImportError("Install google-cloud-bigquery and pandas-gbq") from e
        creds = None
        if self.credentials_json and os.path.exists(self.credentials_json):
            creds = service_account.Credentials.from_service_account_file(self.credentials_json)
        df = pd.read_gbq(sql, project_id=self.project, credentials=creds or None, dialect='standard', configuration={"query": {"useQueryCache": True}})
        return df

class RESTConnector:
    """
    Optional: Pull covariates via REST JSON API.
    Requires: requests
    Example:
      rc = RESTConnector(base_url="https://api.example.com", headers={"Authorization":"Bearer ..."})
      df = rc.get_json("/covariates?from=2025-01-01&to=2025-06-01")
    """
    def __init__(self, base_url: str, headers: dict | None=None, timeout: int = 20):
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}
        self.timeout = timeout

    def get_json(self, path: str) -> pd.DataFrame:
        try:
            import requests
        except Exception as e:
            raise ImportError("Install requests") from e
        url = self.base_url + path
        r = requests.get(url, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        # Heuristic: accept list-of-dicts or dict-of-lists
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            return pd.DataFrame(data)
        raise ValueError("Unsupported JSON shape from RESTConnector")


import requests

class SerperSearchClient:
    """
    Real search client using Serper.dev (Google Search API).
    Requires: SERPER_API_KEY environment variable.
    """
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("SERPER_API_KEY")
        if not self.api_key:
            raise ValueError("SERPER_API_KEY not set")
        self.endpoint = "https://google.serper.dev/search"

    def search(self, queries: list[str], k: int = 5) -> list[dict]:
        headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}
        evidences = []
        for q in queries:
            try:
                resp = requests.post(self.endpoint, headers=headers, json={"q": q})
                resp.raise_for_status()
                data = resp.json()
                for item in data.get("organic", [])[:k]:
                    evidences.append({
                        "title": item.get("title"),
                        "url": item.get("link"),
                        "recency_days": 7,  # placeholder; Serper response has no recency info
                        "confidence": 0.7,
                        "note": item.get("snippet","")
                    })
            except Exception as e:
                evidences.append({
                    "title":"search error",
                    "url":"",
                    "recency_days":999,
                    "confidence":0.0,
                    "note":str(e)
                })
        return evidences[:k]
