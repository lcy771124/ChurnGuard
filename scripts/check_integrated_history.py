"""Run against the local ChurnGuard API, with other requests paused."""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.history_db import History
from backend.app.schemas.prediction import EXAMPLE_CUSTOMER
from backend.app.rag.rag_service import redact

TABLES = ("predictions", "qa_history", "agent_history", "retention_reports")
QUERY = ("Review this subscriber's risk of leaving and save a retention plan "
         "focused on alternatives to terminating their internet contract.")
LOW = "How can I apply for a mortgage in Malaysia?"
checks = {}
report = {"started_utc": datetime.now(timezone.utc).isoformat(), "checks": checks}


def check(label, condition):
    checks[label] = bool(condition)
    print("PASS" if condition else "FAIL", label)
    if not condition:
        raise RuntimeError(label)


def snapshot(db):
    return {t: {x["_id"] for x in db[t].find({}, {"_id": 1})} for t in TABLES}


def verify(client, db):
    health = client.get("/health").raise_for_status().json()
    check("API and MongoDB ready", all(health.get(k) for k in
          ("model_loaded", "rag_ready", "database_ready")))
    before = snapshot(db)
    response = client.post("/qa", json={"question": LOW})
    check("Local QA HTTP 200", response.status_code == 200)
    result = response.json()
    after = snapshot(db)
    added = after["qa_history"] - before["qa_history"]
    check("Local rejection without LLM", result["status"] == "insufficient_knowledge"
          and result["llm_called"] is False and not result["citations"])
    check("Only one new QA record", len(added) == 1 and all(
          after[t] == before[t] for t in TABLES if t != "qa_history"))
    item = db.qa_history.find_one({"_id": next(iter(added))})
    check("QA stored correctly", item["request"] == LOW and item["llm_called"] is False
          and item["answer"] == redact(result["answer"]) and item["status"] == result["status"])
    print("Testing one retention request...", flush=True)
    response = client.post("/agent", json={"request": QUERY, "customer": EXAMPLE_CUSTOMER,
                                           "save_report": True})
    report["agent_http"] = response.status_code
    check(f"Agent HTTP {response.status_code}", response.status_code == 200)
    data = response.json()
    check("Agent completed and saved", data.get("intent") == "retention"
          and data.get("status") == "completed"
          and data.get("tools") == ["prediction", "retrieval", "save_report"])
    final = snapshot(db)
    new = {t: final[t] - after[t] for t in TABLES}
    report["agent_new_records"] = {t: len(new[t]) for t in TABLES}
    print("Agent record counts:", list(report["agent_new_records"].values()))
    check("One new record per collection", all(len(new[t]) == 1 for t in TABLES))
    pred, qa, agent, saved = [db[t].find_one({"_id": next(iter(new[t]))}) for t in TABLES]
    fields = ("churn_probability", "decision_threshold", "predicted_outcome")
    check("Prediction matches agent", all(pred[k] == agent["prediction"][k] ==
          data["prediction"][k] == saved["prediction"][k] for k in fields))
    check("Grounded QA and citation", qa["status"] == "answered"
          and qa["request"] == redact(data["evidence_question"])
          and qa["answer"] == agent["evidence"] == redact(data["evidence"])
          and qa["citations"] == data["citations"] == agent["citations"] == saved["citations"]
          and "DOC08_CH02" in {c["chunk_id"] for c in qa["citations"]})
    check("Agent history content", agent["request"] == redact(QUERY)
          and agent["tools"] == data["tools"] and agent["answer"] == redact(data["answer"]))
    filename = data.get("report_file") or ""
    check("Report linked to agent", re.fullmatch(r"retention_[0-9a-f]{32}\.json", filename)
          and saved["agent_history_id"] == agent["_id"]
          and saved["_id"] == agent["report_file"] == filename)
    file_data = json.loads((ROOT / "reports" / "retention" / filename).read_text(encoding="utf-8"))
    check("JSON and MongoDB agree", saved["answer"] == redact(file_data["answer"]) == agent["answer"]
          and saved["citations"] == file_data["citations"] and saved["tools"] == file_data["tools"]
          and all(saved["prediction"][k] == file_data["prediction"][k] for k in fields))
    report["retention_file"] = filename


if __name__ == "__main__":
    path = ROOT / "reports" / datetime.now(timezone.utc).strftime("integrated_history_%Y%m%d_%H%M%S_%f.json")
    path.parent.mkdir(exist_ok=True)
    history = None
    report["passed"] = False
    try:
        history = History()
        with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=300) as client:
            verify(client, history.db)
        report["passed"] = True
        print("INTEGRATED HISTORY VERIFIED")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        print("STOP:", type(exc).__name__, "at line", __import__("traceback").extract_tb(exc.__traceback__)[-1].lineno)
    finally:
        if history is not None:
            history.close()
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Report:", path.name)
    sys.exit(0 if report["passed"] else 1)
