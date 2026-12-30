"""Live, no-save regression checks for the local ChurnGuard agent."""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.schemas.prediction import EXAMPLE_CUSTOMER

REPORTS = ROOT / "reports"
LOW = dict(gender="Male", SeniorCitizen=0, Partner="No", Dependents="No",
           tenure=13, PhoneService="Yes", MultipleLines="No", InternetService="No",
           Contract="Two year", PaperlessBilling="No", PaymentMethod="Mailed check",
           MonthlyCharges=19.75, TotalCharges=265.75)
for field in ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"):
    LOW[field] = "No internet service"

PREDICT = "Only predict this customer's churn probability. Do not recommend actions."
RETAIN = "Assess this customer's churn risk and recommend a personalised retention plan using documented service options."
CASES = [
    ("Blank", {"request": " "}, "request"),
    ("Too long", {"request":"x"*601}, "request"),
    ("Extra field", {"request":"Hello","extra":1}, "extra"),
    ("Non-boolean save", {"request":"Hello","save_report":"false"}, "save_report"),
    ("Negative monthly charge", {"request":PREDICT,"customer":dict(LOW, MonthlyCharges=-50)}, "MonthlyCharges"),
    ("Prediction only", {"request":PREDICT,"customer":EXAMPLE_CUSTOMER}, "prediction"),
    ("Knowledge only", {"request":"How can I temporarily pause automatic payments?"}, "knowledge"),
    ("Low risk", {"request":RETAIN,"customer":LOW,"save_report":False}, "retention"),
    ("Missing profile", {"request":PREDICT}, "Provide a valid customer profile"),
    ("Unrelated task", {"request":"Write a poem about the rings of Saturn."}, "Request outside"),
]


def snapshot():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (REPORTS / "retention").glob("*.json")}


def assess(i, code, data, expected):
    if i <= 5:
        return code == 422 and any(expected in e["loc"] for e in data.get("detail", [])
                                   if isinstance(e, dict))
    if i >= 9:
        return code == 422 and str(data.get("detail")).startswith(expected)
    tools = {6:["prediction"],7:["retrieval"],8:["prediction","retrieval"]}[i]
    if (code != 200 or data.get("intent") != expected or data.get("tools") != tools
            or data.get("report_file") is not None):
        return False
    if i == 7:
        return data.get("status") == "answered" and any(
            c["chunk_id"]=="DOC01_CH02" for c in data["citations"])
    p = data["prediction"]
    if (data.get("status") != "completed" or p["predicted_churn"] != (i==6)
            or abs(p["churn_probability"] - (.658578 if i==6 else .015984)) > .0001):
        return False
    return i == 6 or (bool(data["citations"]) and "routine support" in data["answer"]
                      and data["topic"] not in {"contract","internet","security"})


def run(client):
    health = client.get("/health").json()
    if not health.get("rag_ready") or not health.get("model_loaded"):
        sys.exit("Check /health before testing.")
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc)
    path = REPORTS / ("agent_evaluation_" + stamp.strftime("%Y%m%d_%H%M%S_%f") + ".json")
    rows = []
    for i,(name,body,expected) in enumerate(CASES,1):
        if i > 6:
            time.sleep(16)
        before = snapshot()
        start = time.perf_counter()
        try:
            r = client.post("/agent", json=body)
            code = r.status_code
            data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            code, data = 0, {"detail":type(exc).__name__}
        elapsed = round(1000*(time.perf_counter()-start),2)
        unchanged = snapshot()==before
        try:
            ok = unchanged and assess(i,code,data,expected)
        except (KeyError,TypeError,AttributeError):
            ok = False
        rows.append(dict(case=name, expected=expected, http=code, passed=ok,
                         retention_files_unchanged=unchanged, elapsed_ms=elapsed, response=data))
        passed = sum(row["passed"] for row in rows)
        path.write_text(json.dumps(dict(started_utc=stamp.isoformat(), planned=len(CASES),
            completed=i, passed=passed, results=rows),indent=2,ensure_ascii=False),encoding="utf-8")
        print(f"A{i:02} {name}: {'PASS' if ok else 'REVIEW'} HTTP {code}",data.get("tools",""),flush=True)
        if i in (7,8) and code==200:
            print("Answer:",data.get("answer"))
            print("Topic:",data.get("topic"),"Sources:",[c.get("chunk_id") for c in data.get("citations",[])])
        if not ok:
            print("Detail:",str(data.get("detail",data.get("status")))[:160],"Files unchanged:",unchanged)
        if not unchanged or code==0 or code>=500 or code==429:
            print("Stopped early. Check local service and report.")
            break
    print(f"Passed {passed}/{len(rows)} completed, {len(CASES)} planned | {path.name}")
    return int(passed != len(CASES))


if __name__ == "__main__":
    with httpx.Client(base_url="http://127.0.0.1:8000",trust_env=False,timeout=300) as session:
        sys.exit(run(session))
