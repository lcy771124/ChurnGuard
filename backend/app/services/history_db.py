"""ChurnGuard request history, using the application account only."""
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from fastapi.encoders import jsonable_encoder
from pymongo import MongoClient
from pymongo.errors import PyMongoError

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
TABLES = ("/predict", "/qa", "/agent")
COLLECTIONS = dict(zip(TABLES, ("predictions", "qa_history", "agent_history")))


class History:
    def __init__(self):
        cfg = {**dotenv_values(ROOT / ".env.db", interpolate=False), **os.environ}
        if (cfg.get("MONGO_USER") != "churnguard_app" or cfg.get("MONGO_DB") != "churnguard"
                or not cfg.get("MONGO_PASSWORD")):
            raise ValueError("Check application database credentials")
        host = cfg.get("MONGO_HOST", "127.0.0.1")
        if host not in ("mongodb", "localhost", "127.0.0.1"):
            raise ValueError("Expected local MongoDB or Compose service")
        self.client = MongoClient(host, 27017, username=cfg["MONGO_USER"],
                                  password=cfg["MONGO_PASSWORD"], authSource="churnguard",
                                  serverSelectionTimeoutMS=2500, connectTimeoutMS=2500,
                                  socketTimeoutMS=4000, retryWrites=False)
        self.db = self.client["churnguard"]

    def ready(self):
        try:
            return set(self.db.list_collection_names()) >= set(COLLECTIONS.values()) | {"retention_reports"}
        except PyMongoError:
            return False

    def close(self):
        self.client.close()


def start_history():
    try:
        return History()
    except (ValueError, OSError, PyMongoError) as exc:
        log.error("History configuration unavailable (%s)", type(exc).__name__)
        return None


def prediction_summary(data):
    out = {k: data[k] for k in ("model", "model_version", "predicted_outcome",
           "predicted_churn", "churn_probability", "decision_threshold") if k in data}
    for key in ("risk_increasing_factors", "risk_reducing_factors"):
        out[key] = [{k: f[k] for k in ("feature", "shap_contribution") if k in f}
                    for f in data.get(key, [])]
    return out


def record_history(request, path, result, question=None):
    """Best effort. Do not fail a completed prediction if MongoDB is offline."""
    history = getattr(request.app.state, "history", None)
    if history is None:
        log.warning("History unavailable for %s", path)
        return result
    try:
        data = jsonable_encoder(result)
        row = {"_id": uuid4().hex, "created_at": datetime.now(timezone.utc), "endpoint": path}
        if path == "/predict":
            row.update(prediction_summary(data))
        else:
            from backend.app.rag.rag_service import redact
            row["request"] = redact(question)
            for key in ("status", "intent", "tools", "answer", "citations", "topic", "rationale",
                        "confidence", "top_score", "llm_called", "model", "total_ms", "usage",
                        "planner_model", "topic_source", "evidence", "evidence_status", "report_file"):
                if key in data:
                    row[key] = redact(data[key]) if key in ("answer", "evidence", "rationale") and isinstance(data[key], str) else data[key]
            if data.get("prediction"):
                row["prediction"] = prediction_summary(data["prediction"])
        history.db[COLLECTIONS[path]].insert_one(row)
        if path == "/agent" and data.get("report_file") and "save_report" in data.get("tools", []):
            history.db["retention_reports"].insert_one({
                **{k:v for k,v in row.items() if k != "request"},
                "agent_history_id": row["_id"], "_id": data["report_file"]})
    except Exception as exc:
        log.error("History write incomplete for %s (%s)", path, type(exc).__name__)
    return result
