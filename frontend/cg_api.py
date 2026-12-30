"""Server-side reads only. Never send the dashboard key to the browser."""
import os
from pathlib import Path
import httpx
from dotenv import dotenv_values

TABLES = {"predictions":"Predictions", "qa_history":"Knowledge Q&A",
          "agent_history":"Agent runs", "retention_reports":"Saved reports"}


def read(path, **params):
    base = os.getenv("API_BASE_URL","http://127.0.0.1:8000").rstrip("/")
    headers = {}
    if path.startswith("/history/"):
        key = os.getenv("HISTORY_API_KEY") or dotenv_values(
            Path(__file__).resolve().parents[1] / ".env.history",
            interpolate=False).get("HISTORY_API_KEY")
        if not key:
            raise RuntimeError("Missing history key. Check .env.history in the project root.")
        headers["X-History-Key"] = key
    try:
        r = httpx.get(base+path, headers=headers, params=params, timeout=10, trust_env=False)
        if r.status_code == 401:
            raise RuntimeError("History access denied. Check that the API and dashboard use the same key.")
        if r.status_code != 200:
            raise RuntimeError(f"{path} returned HTTP {r.status_code}. Check FastAPI and MongoDB.")
        return r.json()
    except (ValueError, httpx.HTTPError) as exc:
        raise RuntimeError("Cannot read ChurnGuard API. Check the Backend terminal and refresh.") from exc


def recent(limit=5):
    rows=[]
    for kind in TABLES:
        rows.extend((kind, row) for row in read("/history/"+kind,limit=limit)["items"])
    return sorted(rows,key=lambda pair:pair[1]["created_at"],reverse=True)[:limit]


if __name__ == "__main__":
    try:
        health=read("/health")
        for k in ["model_loaded","rag_ready","database_ready"]:
            print(k, health[k])
        print("Stored events:",read("/history/summary")["counts"])
        print("Recent rows:",len(recent()))
        if not all(health[k] for k in ["model_loaded","rag_ready","database_ready"]):
            raise RuntimeError("Check service readiness.")
        print("DASHBOARD DATA VERIFIED")
    except RuntimeError as e:
        raise SystemExit(str(e))
