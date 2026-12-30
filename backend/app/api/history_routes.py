"""Read-only history endpoints for the server-side dashboard."""
import os
import secrets
from pathlib import Path
from typing import Literal
from contextlib import contextmanager

from dotenv import dotenv_values
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import APIKeyHeader
from pymongo.errors import PyMongoError

ROOT = Path(__file__).resolve().parents[3]
key_header = APIKeyHeader(name="X-History-Key", auto_error=False)
Kind = Literal["predictions", "qa_history", "agent_history", "retention_reports"]
TABLES = ("predictions", "qa_history", "agent_history", "retention_reports")
FIELDS = ("created_at endpoint model model_version predicted_outcome predicted_churn "
          "churn_probability decision_threshold risk_increasing_factors risk_reducing_factors "
          "status intent tools topic rationale confidence top_score llm_called total_ms usage "
          "planner_model topic_source evidence evidence_status report_file agent_history_id "
          "prediction request answer citations").split()


def authorize(key: str | None = Depends(key_header)):
    expected = os.getenv("HISTORY_API_KEY") or dotenv_values(ROOT / ".env.history", interpolate=False).get("HISTORY_API_KEY")
    if not expected or len(expected) < 32:
        raise HTTPException(503, "History access is not configured.")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "History access denied.")


router = APIRouter(prefix="/history", tags=["History"], dependencies=[Depends(authorize)])


@contextmanager
def database(request):
    history = getattr(request.app.state, "history", None)
    if history is None:
        raise HTTPException(503, "History unavailable.")
    try:
        yield history.db
    except PyMongoError:
        raise HTTPException(503, "History unavailable.") from None


@router.get("/summary", summary="Count stored events, including agent tool calls")
def summary(request: Request):
    """Counts include test requests and repeat calls. They do not count unique customers."""
    with database(request) as db:
        counts = {t: db[t].count_documents({}) for t in TABLES}
        high = db.predictions.count_documents({"predicted_churn": True})
        refused = db.qa_history.count_documents({"status": "insufficient_knowledge"})
        calls = db.qa_history.count_documents({"llm_called": True})
        return {"counts": counts, "predicted_churn_count": high,
                "predicted_churn_fraction": high / counts["predictions"] if counts["predictions"] else None,
                "insufficient_knowledge_count": refused, "qa_with_llm_count": calls}


@router.get("/{kind}", summary="Browse recent records, newest first")
def records(request: Request, kind: Kind, limit: int = Query(10, ge=1, le=50),
            offset: int = Query(0, ge=0, le=100000)):
    with database(request) as db:
        col = db[kind]
        rows = list(col.find({}, {k: 1 for k in FIELDS}).sort(
            [("created_at", -1), ("_id", -1)]).skip(offset).limit(limit))
        for row in rows:
            row["id"] = str(row.pop("_id"))
        return {"collection": kind, "total": col.count_documents({}),
                "limit": limit, "offset": offset, "items": rows}
