"""Run against the existing local API. Uses only the example customer."""
import json
import sys
from pathlib import Path
import httpx

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from backend.app.schemas.prediction import EXAMPLE_CUSTOMER

body = {"request":"Assess this customer's churn risk and recommend a personalised retention plan using documented service options.",
        "customer":EXAMPLE_CUSTOMER,"save_report":True}
with httpx.Client(base_url="http://127.0.0.1:8000",timeout=300,trust_env=False) as client:
    paths = client.get("/openapi.json").json()["paths"]
    print("POST /agent:", "post" in paths.get("/agent",{}))
    if "/agent" not in paths:
        sys.exit("Check main.py and restart Uvicorn.")
    result = client.post("/agent",json=body)
    print("HTTP:",result.status_code)
    if not result.is_success:
        sys.exit(result.text[:450])
    data=result.json()
    print("Intent:",data["intent"],"| Tools:",data["tools"])
    print(data["answer"])
    print(data["rationale"])
    print("Evidence:",data["evidence"])
    print("Citations:",[s["chunk_id"] for s in data["citations"]])
    path=root/"reports"/"retention"/Path(data["report_file"]).name
    saved=json.loads(path.read_text(encoding="utf-8"))
    print("Saved:",path)
    checks = [data["tools"]==["prediction","retrieval","save_report"],
              saved["tools"]==data["tools"], saved["answer"]==data["answer"],
              saved["citations"]==data["citations"],bool(data["citations"]),
              data["status"]=="completed", abs(data["prediction"]["churn_probability"]-.658578)<.0001]
    print("Checks:",sum(checks),"/",len(checks))
    if not all(checks):
        sys.exit("Review the response above.")
